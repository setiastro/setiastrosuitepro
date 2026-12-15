#saspro/blemish_blaster.py
from __future__ import annotations
import math
import numpy as np
from typing import Optional
from PyQt6.QtCore import Qt, QEvent, QPointF, QRunnable, QThreadPool, pyqtSlot, QObject, pyqtSignal, QSettings, QTimer, QByteArray
from PyQt6.QtGui import QImage, QPixmap, QPen, QBrush, QAction, QKeySequence, QColor, QWheelEvent, QIcon
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QGroupBox, QLabel, QPushButton, QSlider, QSizePolicy, QSpinBox,
    QGraphicsView, QGraphicsScene, QGraphicsPixmapItem, QGraphicsEllipseItem, QMessageBox, QScrollArea, QCheckBox, QDoubleSpinBox, QWidget, QFrame, QApplication, QAbstractSpinBox, QLineEdit    
)
from setiastro.saspro.widgets.before_after import display_stretch_params, apply_display_stretch
from setiastro.saspro.widgets.settings_scroll import SettingsScroll

from dataclasses import dataclass
from setiastro.saspro.widgets.themed_buttons import themed_toolbtn
from setiastro.saspro.help_support import make_help_button
from setiastro.saspro.clone_stamp import _circle_mask, _reset_eraser_fill
from setiastro.saspro.eraser_brush import EraserFillPicker, StrokeTiles, fill_dab_inplace, display_fill
from setiastro.saspro.widgets.factory_reset import (
    make_reset_button, snapshot_controls, restore_controls)
from setiastro.saspro.widgets.theme_colors import soft_text

@dataclass
class BlemishOp:
    x: int
    y: int
    radius: int
    feather: float
    opacity: float
    channels: list[int]


# ──────────────────────────────────────────────────────────────────────────────
# Worker
# ──────────────────────────────────────────────────────────────────────────────

class _BBWorkerSignals(QObject):
    finished = pyqtSignal(np.ndarray)

class _BBHealSignals(QObject):
    finished = pyqtSignal(object)   # (y0, x0, patch), or None if the heal failed


class _BlemishWorker(QRunnable):
    """One Blemish heal (blemish_heal.heal_disc): every pixel inside the
    circle is rebuilt from the image around it, none of them is read.

    Reads the dialog's working image without copying it: the dialog is
    disabled until `finished` arrives, so nothing writes to it meanwhile.
    Emits only the circle's bounding box; the dialog pastes it in place.
    """

    def __init__(self, image: np.ndarray, x: int, y: int, radius: int, opacity: float,
                 channels_to_process: list[int], mono: bool = False, feather: float = 0.0):
        super().__init__()
        self.image = image
        self.x, self.y = int(x), int(y)
        self.radius = int(radius)
        self.opacity = float(opacity)
        self.feather = float(feather)   # soft band OUTSIDE the circle, share of r
        self.channels_to_process = list(channels_to_process)
        self.mono = bool(mono)       # 3 identical planes: heal one, copy it
        self.signals = _BBHealSignals()

    @pyqtSlot()
    def run(self):
        result = None
        try:
            from setiastro.saspro.blemish_heal import heal_disc
            chans = [0] if self.mono else self.channels_to_process
            y0, x0, patch = heal_disc(self.image, self.x, self.y, self.radius,
                                      chans, self.opacity, feather=self.feather)
            if self.mono and patch.ndim == 3 and patch.shape[2] > 1:
                patch[..., 1:] = patch[..., :1]
            result = (y0, x0, patch)
        except Exception:
            import logging
            logging.exception("Blemish Blaster: heal failed")
        finally:
            self.image = None        # drop the reference ASAP
        self.signals.finished.emit(result)


class _BBWarmUp(QRunnable):
    """Load the heal's numba kernels off the GUI thread when the dialog
    opens.  The first compiled call in a process costs about a second."""

    @pyqtSlot()
    def run(self):
        try:
            from setiastro.saspro.blemish_heal import warm_up
            warm_up()
        except Exception:
            pass


class _LineDefectWorker(QRunnable):
    """Linear Blaster: heal a straight defect (satellite trail, cosmic ray) by
    sampling parallel lines offset perpendicular to the defect."""
    def __init__(self, image, p0, p1, mid, thickness, feather, opacity,
                 channels_to_process, full_line):
        super().__init__()
        self.image = image.copy()
        self.p0 = (int(p0[0]), int(p0[1]))
        self.p1 = (int(p1[0]), int(p1[1]))
        self.mid = (float(mid[0]), float(mid[1])) if mid is not None else None
        self.thickness = int(thickness)
        self.feather = float(feather)
        self.opacity = float(opacity)
        self.channels_to_process = channels_to_process
        self.full_line = bool(full_line)
        self.signals = _BBWorkerSignals()
        try:
            self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        except Exception:
            pass

    @pyqtSlot()
    def run(self):
        out = self._remove_linear_defect(
            self.image, self.p0, self.p1, self.mid, self.thickness,
            self.feather, self.opacity, self.channels_to_process, self.full_line
        )
        self.image = None  # drop the full-frame working copy ASAP
        self.signals.finished.emit(out)

    def _remove_linear_defect(self, image, p0, p1, mid, thickness, feather, opacity,
                              channels, full_line):
        import math
        import numpy as np

        corrected = image.copy()
        H, W = image.shape[:2]
        ax, ay = float(p0[0]), float(p0[1])
        bx, by = float(p1[0]), float(p1[1])
        if math.hypot(bx - ax, by - ay) < 1e-6:
            return corrected

        # ---- centerline vertices: straight, or a bent quadratic Bézier ----
        bend = mid is not None and (abs(mid[0] - 0.5 * (ax + bx)) > 0.5
                                    or abs(mid[1] - 0.5 * (ay + by)) > 0.5)
        if bend:
            # control point so the curve passes through the handle at t=0.5
            Mx = 2.0 * float(mid[0]) - 0.5 * (ax + bx)
            My = 2.0 * float(mid[1]) - 0.5 * (ay + by)
            arclen = math.hypot(Mx - ax, My - ay) + math.hypot(bx - Mx, by - My)
            n = int(min(64, max(4, arclen / 24.0)))
            verts = []
            for k in range(n + 1):
                t = k / float(n)
                verts.append(((1 - t) ** 2 * ax + 2 * (1 - t) * t * Mx + t * t * bx,
                              (1 - t) ** 2 * ay + 2 * (1 - t) * t * My + t * t * by))
            tanA = (Mx - ax, My - ay)
            tanB = (bx - Mx, by - My)
        else:
            verts = [(ax, ay), (bx, by)]
            tanA = tanB = (bx - ax, by - ay)

        # ---- full-line: straight extensions along the end tangents to the border ----
        if full_line:
            eA = self._ray_rect_exit(ax, ay, -tanA[0], -tanA[1], W, H)
            eB = self._ray_rect_exit(bx, by, tanB[0], tanB[1], W, H)
            if eA is not None:
                verts = [eA] + verts
            if eB is not None:
                verts = verts + [eB]

        # ---- blast each sub-segment into a shared buffer (keep-strongest heal) ----
        alpha = np.zeros((H, W), np.float32)
        T = float(max(1, thickness))
        nseg = len(verts) - 1
        for i in range(nseg):
            cap_start = (i == 0) and (not full_line)
            cap_end   = (i == nseg - 1) and (not full_line)
            self._blast_one_segment(image, corrected, alpha,
                                    verts[i], verts[i + 1], T, feather, opacity,
                                    channels, cap_start, cap_end)
        return corrected

    def _blast_one_segment(self, image, corrected, alpha, P0, P1, T, feather, opacity,
                           channels, cap_start, cap_end):
        import math
        import numpy as np
        import cv2

        H, W = image.shape[:2]
        p0x, p0y = float(P0[0]), float(P0[1])
        p1x, p1y = float(P1[0]), float(P1[1])
        dx, dy = p1x - p0x, p1y - p0y
        Lseg = math.hypot(dx, dy)
        if Lseg < 1e-6:
            return
        ux, uy = dx / Lseg, dy / Lseg
        nx, ny = -uy, ux
        hw = max(0.5, 0.5 * T)
        overlap = max(2.0, hw)           # flat joints overlap so they don't seam
        OFFS = np.array([T, 2 * T, 3 * T, -T, -2 * T, -3 * T], dtype=np.float32)

        pad = hw + overlap + 2.0
        x0 = max(0, int(math.floor(min(p0x, p1x) - pad))); x1 = min(W, int(math.ceil(max(p0x, p1x) + pad)))
        y0 = max(0, int(math.floor(min(p0y, p1y) - pad))); y1 = min(H, int(math.ceil(max(p0y, p1y) + pad)))
        if x0 >= x1 or y0 >= y1:
            return

        jj, ii = np.meshgrid(np.arange(x0, x1, dtype=np.float32),
                             np.arange(y0, y1, dtype=np.float32))
        rx, ry = jj - p0x, ii - p0y
        t = rx * ux + ry * uy
        s = rx * nx + ry * ny
        abss = np.abs(s)

        # distance-to-band: rounded caps at true ends, flat (extended) at joints
        d = abss.copy()
        before = t < 0.0
        after  = t > Lseg
        if cap_start:
            d = np.where(before, np.hypot(jj - p0x, ii - p0y), d)
        else:
            d = np.where(before & (t < -overlap), np.inf, d)
        if cap_end:
            d = np.where(after, np.hypot(jj - p1x, ii - p1y), d)
        else:
            d = np.where(after & (t > Lseg + overlap), np.inf, d)

        band = d <= hw
        if not band.any():
            return

        if feather <= 0:
            wv = band.astype(np.float32)
        else:
            wv = np.clip((hw - d) / (hw * feather), 0.0, 1.0).astype(np.float32) * band.astype(np.float32)
        a_seg = (opacity * wv).astype(np.float32)

        cur = alpha[y0:y1, x0:x1]
        upd = a_seg > cur
        if not upd.any():
            return

        t_lo = 0.0 if cap_start else -overlap
        t_hi = Lseg if cap_end else (Lseg + overlap)
        nT = max(1, int(math.ceil(t_hi - t_lo)) + 1)
        col = np.clip(np.round(t - t_lo).astype(np.int32), 0, nT - 1)
        tcols = t_lo + np.arange(nT, dtype=np.float32)
        cxs = p0x + tcols * ux
        cys = p0y + tcols * uy
        nS = max(1, int(round(2 * hw)) + 1)
        srel = np.arange(nS, dtype=np.float32) - (nS - 1) * 0.5
        MX = cxs[None, :] + srel[:, None] * nx
        MY = cys[None, :] + srel[:, None] * ny

        is_mono = (image.ndim == 2)
        n_ch = 1 if is_mono else image.shape[2]

        for c in channels:
            if is_mono:
                plane = image
            elif n_ch == 1:
                plane = image[..., 0]
            elif c < n_ch:
                plane = image[..., c]
            else:
                continue
            plane = np.ascontiguousarray(plane, dtype=np.float32)

            tgt = cv2.remap(plane, MX, MY, interpolation=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REFLECT101)
            tgt_med = np.median(tgt, axis=0)
            off_med = np.empty((6, nT), np.float32)
            for oi in range(6):
                osamp = cv2.remap(plane, MX + OFFS[oi] * nx, MY + OFFS[oi] * ny,
                                  interpolation=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REFLECT101)
                off_med[oi] = np.median(osamp, axis=0)
            order = np.argsort(np.abs(off_med - tgt_med[None, :]), axis=0)[:3, :]
            sel_px = OFFS[order][:, col]

            samp = np.empty((3,) + jj.shape, np.float32)
            for k in range(3):
                samp[k] = cv2.remap(plane,
                                    (jj + sel_px[k] * nx).astype(np.float32),
                                    (ii + sel_px[k] * ny).astype(np.float32),
                                    interpolation=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REFLECT101)
            healed = np.median(samp, axis=0)

            orig = plane[y0:y1, x0:x1]
            out = (1.0 - a_seg) * orig + a_seg * healed
            if is_mono:
                blk = corrected[y0:y1, x0:x1]
            elif n_ch == 1:
                blk = corrected[y0:y1, x0:x1, 0]
            else:
                blk = corrected[y0:y1, x0:x1, c]
            blk[upd] = out[upd]

        alpha[y0:y1, x0:x1] = np.where(upd, a_seg, cur)

    @staticmethod
    def _ray_rect_exit(px, py, dx, dy, W, H):
        """Point where the ray (px,py)+t·(dx,dy), t>0, exits the image rect."""
        import math
        L = math.hypot(dx, dy)
        if L < 1e-9:
            return None
        ux, uy = dx / L, dy / L
        ts = []
        if abs(ux) > 1e-9:
            for xb in (0.0, W - 1.0):
                t = (xb - px) / ux
                if t > 1e-6 and -1.0 <= (py + t * uy) <= H:
                    ts.append(t)
        if abs(uy) > 1e-9:
            for yb in (0.0, H - 1.0):
                t = (yb - py) / uy
                if t > 1e-6 and -1.0 <= (px + t * ux) <= W:
                    ts.append(t)
        if not ts:
            return None
        t = min(ts)
        return (px + t * ux, py + t * uy)

    @staticmethod
    def _chord_trange(ax, ay, ux, uy, W, H):
        """Arc-length range where the infinite line A + t*u crosses the image rect."""
        import math
        cand = []
        if abs(ux) > 1e-9:
            for xb in (0.0, W - 1.0):
                t = (xb - ax) / ux; y = ay + t * uy
                if -1.0 <= y <= H:
                    cand.append(t)
        if abs(uy) > 1e-9:
            for yb in (0.0, H - 1.0):
                t = (yb - ay) / uy; x = ax + t * ux
                if -1.0 <= x <= W:
                    cand.append(t)
        if not cand:
            return None, None
        return min(cand), max(cand)

# ──────────────────────────────────────────────────────────────────────────────
# Dialog
# ──────────────────────────────────────────────────────────────────────────────

# === SASpro Banding Blaster (v1) ===
class _BandingWorker(QRunnable):
    """Row/column banding reducer.

    Algorithm ported from CanonBandingReduction.js v0.9.1 by
    Georg Viehoever (2009-2013, GPLv3), originally a PixInsight
    JavaScript.  Ported to Python/NumPy for SASpro (also GPLv3) by
    Franklin Marek, 2026.  All credit for the algorithm goes to
    Georg Viehoever.

    Per channel: subtract (rowMedian - globalMedian) * amount from
    each row.  Optional highlight protection excludes pixels
    brighter than globalMedian + sigma*robustSigma from the per-row
    median, so stars and bright features do not bias the estimate.
    """

    def __init__(self, image: np.ndarray, *, amount: float,
                 protect_highlights: bool, sigma: float,
                 direction: str = "horizontal",
                 channels_to_process: list[int] | None = None):
        super().__init__()
        self.image = image.copy()
        self.amount = float(amount)
        self.protect = bool(protect_highlights)
        self.sigma = float(sigma)
        self.direction = str(direction).lower()
        # None means "all channels the array actually has"
        self.channels_to_process = channels_to_process
        self.signals = _BBWorkerSignals()
        try:
            self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        except Exception:
            pass

    @pyqtSlot()
    def run(self):
        out = self._reduce_banding(self.image, self.amount,
                                   self.protect, self.sigma,
                                   self.direction,
                                   self.channels_to_process)
        self.image = None  # drop the full-frame working copy ASAP
        self.signals.finished.emit(out)

    @staticmethod
    def _reduce_banding(image: np.ndarray, amount: float,
                        protect: bool, sigma: float, direction: str,
                        channels_to_process):
        # The math lives in banding_blaster (the standalone Banding Blaster
        # tool), so this mode and the tool give the same pixels.
        from setiastro.saspro.banding_blaster import reduce_banding
        return reduce_banding(image, amount=amount, protect_highlights=protect,
                              sigma=sigma, direction=direction,
                              channels=channels_to_process)


class BlemishBlasterDialogPro(QDialog):
    """
    Interactive blemish remover (preview + click to heal) that writes back to the
    provided document when 'Apply' is pressed.
    """
    def __init__(self, parent, doc):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Blemish Blaster"))
        self.setWindowFlag(Qt.WindowType.Window, True)
        import platform
        if platform.system() == "Darwin":
            self.setWindowFlag(Qt.WindowType.Tool, True)  
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setModal(False)
        # Without this, close() only hides the dialog and every reopen leaves
        # another full-size preview pixmap + scene as a zombie child of MainWindow.
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setMinimumSize(900, 650)
        self._did_initial_fit = False

        self._doc = doc
        base = getattr(doc, "image", None)
        if base is None:
            raise RuntimeError("Document has no image.")

        # normalize to float32 [0..1]
        self._orig_shape = base.shape
        self._orig_mono = (base.ndim == 2) or (base.ndim == 3 and base.shape[2] == 1)

        img = np.asarray(base, dtype=np.float32)
        if img.dtype.kind in "ui":
            # Best-effort normalize
            maxv = float(np.nanmax(img)) or 1.0
            img = img / max(1.0, maxv)
        img = np.clip(img, 0.0, 1.0).astype(np.float32, copy=False)

        # display buffer is 3-channels for visualization
        if img.ndim == 2:
            img3 = np.repeat(img[:, :, None], 3, axis=2)
        elif img.ndim == 3 and img.shape[2] == 1:
            img3 = np.repeat(img, 3, axis=2)
        elif img.ndim == 3 and img.shape[2] >= 3:
            img3 = img[:, :, :3]
        else:
            raise ValueError(f"Unsupported image shape: {img.shape}")

        self._image   = img3.copy()      # linear, edited by worker
        self._display = self._image.copy()

        # ── Scene/View (unchanged) ─────────────────────────────────────────
        self.scene = QGraphicsScene(self)
        self.view  = QGraphicsView(self.scene)
        self.view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.pix   = QGraphicsPixmapItem()
        self.scene.addItem(self.pix)

        self.circle = QGraphicsEllipseItem()
        self.circle.setPen(QPen(QColor(255, 0, 0), 2, Qt.PenStyle.DashLine))
        self.circle.setBrush(QBrush(Qt.BrushStyle.NoBrush))
        self.circle.setVisible(False)
        self.scene.addItem(self.circle)
        # Blemish mode: outer edge of the feather band (fainter, dotted)
        self.circle_outer = QGraphicsEllipseItem()
        _pen = QPen(QColor(255, 0, 0, 190), 1.5)
        _pen.setDashPattern([2.0, 3.0])  # short dashes; DotLine breaks up
        _pen.setCosmetic(True)           # same on-screen width at any zoom
        self.circle_outer.setPen(_pen)
        self.circle_outer.setBrush(QBrush(Qt.BrushStyle.NoBrush))
        self.circle_outer.setVisible(False)
        self.scene.addItem(self.circle_outer)

        # ── Linear Blaster overlay items ──────────────────────────
        from PyQt6.QtWidgets import QGraphicsLineItem, QGraphicsPathItem
        self._mode = 0                  # 0 = Blemish, 1 = Linear
        self._lin_pts = []              # scene-coord endpoints (0, 1, or 2 QPointF)
        self._lin_mid = None            # bend control handle (QPointF), set once 2 pts exist
        self._lin_drag = None           # 0/1 = endpoint, 2 = mid handle, or None
        self._lin_line = QGraphicsPathItem()   # centerline (straight or bent)
        self._lin_line.setPen(QPen(QColor(0, 200, 255), 2, Qt.PenStyle.DashLine))
        self._lin_line.setBrush(QBrush(Qt.BrushStyle.NoBrush))
        self._lin_line.setVisible(False)
        self.scene.addItem(self._lin_line)
        self._lin_mid_handle = QGraphicsEllipseItem()
        self._lin_mid_handle.setPen(QPen(QColor(120, 255, 120), 2))
        self._lin_mid_handle.setBrush(QBrush(QColor(120, 255, 120, 80)))
        self._lin_mid_handle.setVisible(False)
        self.scene.addItem(self._lin_mid_handle)
        self._lin_ext = QGraphicsLineItem()   # dim extension for full-line preview
        self._lin_ext.setPen(QPen(QColor(0, 200, 255, 110), 1, Qt.PenStyle.DotLine))
        self._lin_ext.setVisible(False)
        self.scene.addItem(self._lin_ext)
        from PyQt6.QtWidgets import QGraphicsPathItem
        self._lin_band = QGraphicsPathItem()  # thickness outline (what gets blasted)
        self._lin_band.setPen(QPen(QColor(255, 80, 80), 1, Qt.PenStyle.DashLine))
        self._lin_band.setBrush(QBrush(Qt.BrushStyle.NoBrush))
        self._lin_band.setVisible(False)
        self.scene.addItem(self._lin_band)
        self._lin_handles = []
        for _ in range(2):
            hnd = QGraphicsEllipseItem()
            hnd.setPen(QPen(QColor(0, 200, 255), 2))
            hnd.setBrush(QBrush(QColor(0, 200, 255, 70)))
            hnd.setVisible(False)
            self.scene.addItem(hnd)
            self._lin_handles.append(hnd)

        # scroll container
        self.scroll = QScrollArea(self)
        self.scroll.setWidgetResizable(True)
        self.scroll.setWidget(self.view)
        self.scroll.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        # --- Zoom controls (buttons) ---------------------------------
        # --- Zoom controls (standard themed toolbuttons) ---------------
        self._zoom = 1.0  # initial zoom factor

        self.btn_zoom_out = themed_toolbtn("zoom-out", self.tr("Zoom Out"))
        self.btn_zoom_in  = themed_toolbtn("zoom-in", self.tr("Zoom In"))
        self.btn_zoom_fit = themed_toolbtn("zoom-fit-best", self.tr("Fit to Preview"))


        # ── Controls
        ctrls = QGroupBox(self.tr("Controls"))
        form  = QFormLayout(ctrls)

        # existing sliders (now each paired with a live spinbox)
        self.s_radius  = QSlider(Qt.Orientation.Horizontal); self.s_radius.setRange(1, 900); self.s_radius.setValue(12)
        self.s_feather = QSlider(Qt.Orientation.Horizontal); self.s_feather.setRange(0, 100); self.s_feather.setValue(50)
        self.s_opacity = QSlider(Qt.Orientation.Horizontal); self.s_opacity.setRange(0, 100); self.s_opacity.setValue(100)

        self.sb_radius  = self._mk_slider_spin(self.s_radius,  suffix=" px")
        self.sb_feather = self._mk_slider_spin(self.s_feather, suffix=" %")
        self.sb_opacity = self._mk_slider_spin(self.s_opacity, suffix=" %")

        form.addRow(self.tr("Radius:"),  self._slider_spin_row(self.s_radius,  self.sb_radius))
        form.addRow(self.tr("Feather:"), self._slider_spin_row(self.s_feather, self.sb_feather))
        form.addRow(self.tr("Opacity:"), self._slider_spin_row(self.s_opacity, self.sb_opacity))
        # one tooltip per row: the slider, its spin box and the row label
        for _sl, _sb, _tip in (
            (self.s_radius, self.sb_radius, self.tr(
                "Brush size in image pixels, shown as the red circle on the preview "
                "(Blemish and Eraser modes). A Blemish heal rebuilds everything inside "
                "the circle. Keys [ and ] change it by 2 px.")),
            (self.s_feather, self.sb_feather, self.tr(
                "Soft edge, as a share of the brush size. Blemish: everything inside "
                "the red circle is rebuilt, and a band out to the dotted circle fades "
                "back to the original. Raise it when a glow or halo around the defect "
                "leaves a visible disc; 0% stops at the circle. Eraser and Linear "
                "Blaster: the soft edge of the brush or band; 0% = hard edge, 100% = "
                "fades all the way from the center.")),
            (self.s_opacity, self.sb_opacity, self.tr(
                "How strongly the result replaces the original. 100% replaces it "
                "fully; 50-70% lets some of the structure underneath show through.")),
        ):
            _lbl = form.labelForField(_sl.parentWidget())
            for _w in (_sl, _sb, _lbl):
                if _w is not None:
                    _w.setToolTip(_tip)
        # Feather: Blemish = soft band OUTSIDE the circle (the circle itself is
        # always fully rebuilt); Eraser / Linear = soft edge inside the brush or
        # band.  Banding works on the whole frame and hides it.
        self._feather_row = self.s_feather.parentWidget()
        self.lbl_feather = form.labelForField(self._feather_row)
        # Radius and Opacity: the brush; Halo mode has its own controls
        self._radius_row = self.s_radius.parentWidget()
        self.lbl_radius = form.labelForField(self._radius_row)
        self._opacity_row = self.s_opacity.parentWidget()
        self.lbl_opacity = form.labelForField(self._opacity_row)

        # ── Mode + Linear Blaster controls ────────────────────────
        from PyQt6.QtWidgets import QRadioButton, QButtonGroup
        self.rb_blemish = QRadioButton(self.tr("Blemish Blaster"))
        self.rb_linear  = QRadioButton(self.tr("Linear Blaster"))
        self.rb_banding = QRadioButton(self.tr("Banding Blaster"))
        self.rb_eraser  = QRadioButton(self.tr("Eraser"))
        self.rb_halo    = QRadioButton(self.tr("Halo Blaster"))
        self.rb_halo.setToolTip(self.tr(
            "Remove a star halo or reflection ghost: drag an ellipse around it on the "
            "preview. The halo is measured in rings and a model of it is subtracted: "
            "check it with Live preview, then click Blast Halo."))
        self.rb_eraser.setToolTip(self.tr(
            "Paint black, the image median or a chosen color with the brush, "
            "e.g. to remove nebula left in a stars-only image."))
        self.rb_blemish.setToolTip(self.tr(
            "Heal anything you can circle (a dust mote, leftover star, reflection, "
            "smudge or short streak): click it on the preview. Everything inside the "
            "circle is rebuilt from the image around it, matching the edge, texture "
            "and grain."))
        self.rb_linear.setToolTip(self.tr(
            "Heal a straight or curved line, such as a satellite or airplane trail: "
            "click both ends on the preview, then click Blast Line."))
        self.rb_banding.setToolTip(self.tr(
            "Even out horizontal or vertical stripes (banding) across the whole image "
            "with the Blast Banding button. Clicks on the preview do nothing in this mode."))
        self.rb_blemish.setChecked(True)
        self._mode_group = QButtonGroup(self)
        self._mode_group.addButton(self.rb_blemish, 0)
        self._mode_group.addButton(self.rb_linear, 1)
        self._mode_group.addButton(self.rb_banding, 2)
        self._mode_group.addButton(self.rb_eraser, 3)
        self._mode_group.addButton(self.rb_halo, 4)
        from PyQt6.QtWidgets import QGridLayout
        _mode_row = QGridLayout()
        _mode_row.setContentsMargins(0, 0, 0, 0)
        _mode_row.addWidget(self.rb_blemish, 0, 0); _mode_row.addWidget(self.rb_linear, 0, 1)
        _mode_row.addWidget(self.rb_banding, 0, 2)
        _mode_row.addWidget(self.rb_eraser, 1, 0); _mode_row.addWidget(self.rb_halo, 1, 1)
        _mode_row.setColumnStretch(3, 1)
        _mode_w = QWidget(self); _mode_w.setLayout(_mode_row)
        form.addRow(self.tr("Mode:"), _mode_w)

        # ── Eraser: paint a fill with the brush ───────────────────
        self.lbl_fill = QLabel(self.tr("Fill:"))
        self.eraser_fill = EraserFillPicker(lambda: self._image, self._orig_mono, self)
        form.addRow(self.lbl_fill, self.eraser_fill)
        self._erasing = False         # a stroke is in progress
        self._erase_last = None       # last dab position (scene coords)
        self._erase_tiles = None      # StrokeTiles: this stroke's undo
        self._erase_fill = None       # this stroke's fill, image values
        self._erase_fill_disp = None  # ... and as the preview shows it
        self._erase_refresh = QTimer(self)
        self._erase_refresh.setSingleShot(True)
        self._erase_refresh.timeout.connect(self._erase_show)

        self.lbl_thickness = QLabel(self.tr("Thickness:"))
        self.s_thickness = QSlider(Qt.Orientation.Horizontal)
        self.s_thickness.setRange(1, 100); self.s_thickness.setValue(10)
        self.sb_thickness = self._mk_slider_spin(self.s_thickness, suffix=" px")
        self._thickness_row = self._slider_spin_row(self.s_thickness, self.sb_thickness)
        _tip = self.tr("Width of the healed band in pixels, outlined in red on the preview. "
                       "Set it a little wider than the trail.")
        for _w in (self.lbl_thickness, self.s_thickness, self.sb_thickness):
            _w.setToolTip(_tip)
        form.addRow(self.lbl_thickness, self._thickness_row)
        # keep the outline in sync while dragging thickness
        self.s_thickness.valueChanged.connect(lambda _=None: self._lin_refresh())

        self.rb_extent_seg  = QRadioButton(self.tr("Segment"))
        self.rb_extent_full = QRadioButton(self.tr("Full line across image"))
        self.rb_extent_seg.setChecked(True)
        self._extent_group = QButtonGroup(self)
        self._extent_group.addButton(self.rb_extent_seg, 0)
        self._extent_group.addButton(self.rb_extent_full, 1)
        _ext_row = QHBoxLayout()
        _ext_row.addWidget(self.rb_extent_seg); _ext_row.addWidget(self.rb_extent_full)
        _ext_row.addStretch(1)
        self.ext_w = QWidget(self); self.ext_w.setLayout(_ext_row)
        self.lbl_extent = QLabel(self.tr("Blast extent:"))
        self.rb_extent_seg.setToolTip(self.tr("Heal only between the two points you placed."))
        self.rb_extent_full.setToolTip(self.tr(
            "Extend the line to both image edges, for a trail that runs out of the frame."))
        self.lbl_extent.setToolTip(self.tr(
            "Segment heals between your two points; Full line extends the line to both "
            "image edges."))
        form.addRow(self.lbl_extent, self.ext_w)

        self.btn_blast_line = QPushButton(self.tr("⚡ Blast Line"))
        self.btn_blast_line.setToolTip(self.tr(
            "Heal everything inside the red outline. Available once both ends of the "
            "line are placed on the preview. Undo with Ctrl+Z."))
        self.btn_blast_line.setEnabled(False)
        form.addRow("", self.btn_blast_line)

        # ── Banding Blaster controls ─────────────────────────────
        # Direction (horizontal = Canon DSLR row-banding; vertical =
        # some CMOS column-banding)
        self.rb_band_horiz = QRadioButton(self.tr("Horizontal"))
        self.rb_band_vert  = QRadioButton(self.tr("Vertical"))
        self.rb_band_horiz.setChecked(True)
        self._band_dir_group = QButtonGroup(self)
        self._band_dir_group.addButton(self.rb_band_horiz, 0)
        self._band_dir_group.addButton(self.rb_band_vert, 1)
        _band_dir_row = QHBoxLayout()
        _band_dir_row.addWidget(self.rb_band_horiz)
        _band_dir_row.addWidget(self.rb_band_vert)
        _band_dir_row.addStretch(1)
        self.band_dir_w = QWidget(self); self.band_dir_w.setLayout(_band_dir_row)
        self.lbl_band_dir = QLabel(self.tr("Direction:"))
        self.rb_band_horiz.setToolTip(self.tr(
            "Fix horizontal stripes (row banding), the usual Canon DSLR pattern."))
        self.rb_band_vert.setToolTip(self.tr(
            "Fix vertical stripes (column banding), seen on some CMOS cameras."))
        self.lbl_band_dir.setToolTip(self.tr(
            "Horizontal fixes stripes running left to right (rows); Vertical fixes "
            "stripes running top to bottom (columns)."))
        form.addRow(self.lbl_band_dir, self.band_dir_w)

        # Amount: 0.0 .. 4.0, default 1.0 (matches Georg's default)
        self.sb_band_amount = QDoubleSpinBox(self)
        self.sb_band_amount.setRange(0.0, 4.0)
        self.sb_band_amount.setSingleStep(0.05)
        self.sb_band_amount.setDecimals(2)
        self.sb_band_amount.setValue(1.0)
        self.sb_band_amount.setToolTip(self.tr(
            "Strength of the correction. 1.0 brings every row's background level to "
            "the image's overall level; lower values correct partly. Above 1.0 "
            "over-corrects and is rarely useful."))
        self.lbl_band_amount = QLabel(self.tr("Amount:"))
        self.lbl_band_amount.setToolTip(self.sb_band_amount.toolTip())
        form.addRow(self.lbl_band_amount, self.sb_band_amount)

        # Highlight protection
        self.cb_band_protect = QCheckBox(self.tr("Protect highlights"))
        self.cb_band_protect.setChecked(True)
        self.cb_band_protect.setToolTip(self.tr(
            "Exclude bright pixels (stars, DSO cores) from the per-row "
            "median so they don't bias the correction. Recommended ON "
            "for astronomical images."))
        form.addRow("", self.cb_band_protect)

        # Sigma: rejection threshold in robust-sigma units
        self.sb_band_sigma = QDoubleSpinBox(self)
        self.sb_band_sigma.setRange(0.01, 5.0)
        self.sb_band_sigma.setSingleStep(0.1)
        self.sb_band_sigma.setDecimals(2)
        self.sb_band_sigma.setValue(1.0)
        self.sb_band_sigma.setToolTip(self.tr(
            "How far above the background, in noise units (sigma), a pixel may be "
            "before Protect highlights leaves it out. Lower = leaves out more. "
            "1.0 suits most images; try 0.3-0.5 on dense star fields."))
        self.lbl_band_sigma = QLabel(self.tr("Sigma:"))
        self.lbl_band_sigma.setToolTip(self.sb_band_sigma.toolTip())
        form.addRow(self.lbl_band_sigma, self.sb_band_sigma)
        # Enable/disable sigma with the checkbox
        self.cb_band_protect.toggled.connect(
            lambda on: (self.sb_band_sigma.setEnabled(on),
                        self.lbl_band_sigma.setEnabled(on)))

        # Blast button
        self.btn_blast_banding = QPushButton(self.tr("⚡ Blast Banding"))
        self.btn_blast_banding.setToolTip(self.tr(
            "Apply the banding reduction to the whole image. "
            "Undoable."))
        form.addRow("", self.btn_blast_banding)

        # Credit line (small, unobtrusive)
        self.lbl_band_credit = QLabel(self.tr(
            "Algorithm: CanonBandingReduction by Georg Viehoever (GPLv3, 2009-2013)"))
        self.lbl_band_credit.setStyleSheet("color:#888; font-size:10px;")
        self.lbl_band_credit.setWordWrap(True)
        form.addRow(self.lbl_band_credit)

        # Start hidden (Blemish mode is default)
        for _w in (self.lbl_fill, self.eraser_fill,
                   self.lbl_thickness, self._thickness_row,
                   self.lbl_extent, self.ext_w, self.btn_blast_line,
                   self.lbl_band_dir, self.band_dir_w,
                   self.lbl_band_amount, self.sb_band_amount,
                   self.cb_band_protect,
                   self.lbl_band_sigma, self.sb_band_sigma,
                   self.btn_blast_banding, self.lbl_band_credit):
            _w.setVisible(False)
        self._set_feather_visible(True)     # Blemish mode uses it too

        self.btn_blast_banding.clicked.connect(self._blast_banding)
        self.rb_blemish.toggled.connect(self._on_mode_changed)
        self.rb_banding.toggled.connect(self._on_mode_changed)
        self.rb_eraser.toggled.connect(self._on_mode_changed)
        self.rb_halo.toggled.connect(self._on_mode_changed)
        self.rb_extent_full.toggled.connect(lambda _=None: self._lin_refresh())
        self.btn_blast_line.clicked.connect(self._blast_line)
        self.lbl_bracket_help = QLabel(self.tr(
            "Tip: Use [ and ] to decrease/increase brush size. "
            "Hold Space and drag to pan."))
        self.lbl_bracket_help.setStyleSheet("color:#888;")
        self.lbl_bracket_help.setWordWrap(True)
        # (lbl_bracket_help is placed in the Zoom box instead — see layout below)
        # --- PREVIEW AUTOSTRETCH (display only) ---
        self.cb_autostretch = QCheckBox(self.tr("Auto-stretch preview"))
        self.cb_autostretch.setChecked(True)
        form.addRow(self.cb_autostretch)

        self.s_target_median = QDoubleSpinBox()
        self.s_target_median.setRange(0.01, 0.60)
        self.s_target_median.setSingleStep(0.01)
        self.s_target_median.setDecimals(3)
        self.s_target_median.setValue(0.25)
        form.addRow(self.tr("Target median:"), self.s_target_median)

        self.cb_linked = QCheckBox(self.tr("Linked color channels"))
        self.cb_linked.setChecked(True)
        form.addRow(self.cb_linked)
        self.cb_autostretch.setToolTip(self.tr(
            "Brighten the preview so faint defects show on linear data. "
            "Display only: the image itself is not changed."))
        _tip = self.tr("How bright the stretched preview is. Higher = brighter; "
                       "default 0.25. Display only.")
        self.s_target_median.setToolTip(_tip)
        _lbl = form.labelForField(self.s_target_median)
        if _lbl is not None:
            _lbl.setToolTip(_tip)
        self.cb_linked.setToolTip(self.tr(
            "Stretch R, G and B together, keeping the color balance. Uncheck to see "
            "through a strong color cast. Display only."))

        # react to UI
        self.cb_autostretch.toggled.connect(self._update_display_autostretch)
        self.s_target_median.valueChanged.connect(self._update_display_autostretch)
        self.cb_linked.toggled.connect(self._update_display_autostretch)
        # (nice-to-have: disable fields when off)
        self.cb_autostretch.toggled.connect(lambda on: (self.s_target_median.setEnabled(on),
                                                        self.cb_linked.setEnabled(on)))

        # buttons / layout (unchanged)
        bb = QHBoxLayout()

        self.btn_undo  = QPushButton(self.tr("Undo"))
        self.btn_redo  = QPushButton(self.tr("Redo"))
        self.btn_apply = QPushButton(self.tr("Apply to Document"))
        self.btn_reset = make_reset_button(self)
        self.btn_close = QPushButton(self.tr("Close"))
        self.btn_undo.setToolTip(self.tr(
            "Undo the last heal, line, banding pass, halo or eraser stroke in this "
            "window (Ctrl+Z). Up to 20 steps."))
        self.btn_redo.setToolTip(self.tr("Redo the last undone step (Ctrl+Y)."))
        self.btn_apply.setToolTip(self.tr(
            "Write the edited image back to its image window as one undoable step, "
            "then close. Close without applying discards the edits.\n\n"
            "Halo Blaster: Live preview only overlays the correction — use "
            "⚡ Blast Halo first (or choose Blast & Apply when prompted)."))

        self.btn_undo.setEnabled(False)
        self.btn_redo.setEnabled(False)

        bb.addStretch()
        bb.addWidget(self.btn_undo)
        bb.addWidget(self.btn_redo)
        bb.addSpacing(12)
        bb.addWidget(self.btn_apply)
        bb.addWidget(self.btn_reset)
        bb.addWidget(self.btn_close)

        # ─────────────────────────────────────────────────────────────
        # Layout: Left = Controls, Right = Preview (so preview gets height)
        # ─────────────────────────────────────────────────────────────
        root = QHBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(10)

        # ---- LEFT: Zoom + Controls + Buttons (scrollable on small screens) ----
        left = QVBoxLayout()
        left.setSpacing(10)

        zoom_box = QGroupBox(self.tr("Zoom"))
        zoom_lay = QVBoxLayout(zoom_box)
        zoom_lay.setSpacing(6)

        _zoom_btn_row = QHBoxLayout()
        _zoom_btn_row.addStretch(1)
        _zoom_btn_row.addWidget(self.btn_zoom_out)
        _zoom_btn_row.addWidget(self.btn_zoom_in)
        _zoom_btn_row.addWidget(self.btn_zoom_fit)
        _zoom_btn_row.addStretch(1)
        zoom_lay.addLayout(_zoom_btn_row)

        # setText here rather than at construction so this block is the single
        # source of truth for the hint wording.
        self.lbl_bracket_help.setText(self._preview_hint())
        soft_text(self.lbl_bracket_help)
        self.lbl_bracket_help.setWordWrap(True)
        self.lbl_bracket_help.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        zoom_lay.addWidget(self.lbl_bracket_help)

        left.addWidget(zoom_box)
        left.addWidget(ctrls, 0)

        # Halo Blaster mode: its controls sit under Controls, shown in that mode
        from setiastro.saspro.halo_blaster import HaloBlasterMode
        self._halo = HaloBlasterMode(self)
        left.addWidget(self._halo.panel, 0)
        left.addStretch(1)

        btn_row = QWidget(self)
        btn_row.setLayout(bb)

        # Grip + help: their own row at the bottom of the controls column
        from setiastro.saspro.shortcuts import ShortcutGrip
        self.btn_help = make_help_button("blemish_blaster", self)
        grip_row = QHBoxLayout()
        grip_row.setContentsMargins(0, 0, 0, 0)
        grip_row.addWidget(ShortcutGrip("blemish_blaster", self))
        grip_row.addStretch(1)
        grip_row.addWidget(self.btn_help)

        left_widget = QWidget(self)
        left_widget.setLayout(left)

        # The settings scroll when the window is too short for them (Halo mode
        # is tall); the buttons stay below them, and the grip row at the bottom.
        left_scroll = SettingsScroll(self)
        left_scroll.setMinimumWidth(320)   # tweak 300–360
        left_scroll.setWidget(left_widget)
        self._left_scroll = left_scroll

        left_col = QWidget(self)
        _lc = QVBoxLayout(left_col)
        _lc.setContentsMargins(0, 0, 0, 0)
        _lc.setSpacing(10)
        _lc.addWidget(left_scroll, 0)
        _lc.addWidget(btn_row, 0)
        _lc.addStretch(1)
        _lc.addLayout(grip_row)

        # ---- vertical separator ----
        sep = QFrame(self)
        sep.setFrameShape(QFrame.Shape.VLine)
        sep.setFrameShadow(QFrame.Shadow.Sunken)

        # ---- RIGHT: Preview ----
        right = QVBoxLayout()
        right.setSpacing(8)
        right.addWidget(self.scroll, 1)

        # Add in order: controls left, preview right
        root.addWidget(left_col, 0)
        root.addWidget(sep)
        root.addLayout(right, 1)


        # behavior
        self._threadpool = QThreadPool.globalInstance()
        self._heal_pre_patch = None
        self._threadpool.start(_BBWarmUp())   # numba kernels, before the first click
        self.view.setMouseTracking(True)
        self.view.viewport().installEventFilter(self)

        # ── Spacebar pan ──────────────────────────────────────────
        # Filtered at the application level because a focused QPushButton
        # (Undo/Apply/...) consumes Space as an activation key, so the dialog's
        # own keyPressEvent never sees it.
        self._space_pan = False
        self._space_prev_drag = None
        try:
            QApplication.instance().installEventFilter(self)
        except Exception:
            pass

        # zoom buttons
        self.btn_zoom_out.clicked.connect(lambda: self._set_zoom(self._zoom / 1.25))
        self.btn_zoom_in.clicked.connect(lambda: self._set_zoom(self._zoom * 1.25))
        self.btn_zoom_fit.clicked.connect(self._fit_view)

        self.btn_apply.clicked.connect(self._commit_to_doc)
        self.btn_reset.clicked.connect(self._reset_to_factory)
        self.btn_close.clicked.connect(self.reject)
        self.btn_undo.clicked.connect(self._undo_step)
        self.btn_redo.clicked.connect(self._redo_step)
        # undo/redo inside dialog (simple)
        self._undo, self._redo = [], []
        self._update_undo_redo_buttons()

        self._update_display_autostretch()
        #self._fit_view()

        # # === SASpro Blaster shortcut fix v1 ===
        # Ctrl+Z / Ctrl+Y removed from the QAction list to avoid an
        # "Ambiguous shortcut overload" clash with the main window.
        # They're intercepted below via event()/keyPressEvent so the
        # dialog wins whenever it has focus, and the main window
        # keeps its own Ctrl+Z when the dialog doesn't.
        a_radius_down = QAction(self)
        a_radius_down.setShortcut(QKeySequence(Qt.Key.Key_BracketLeft))
        a_radius_down.triggered.connect(lambda: self._adjust_brush_radius(-2))

        a_radius_up = QAction(self)
        a_radius_up.setShortcut(QKeySequence(Qt.Key.Key_BracketRight))
        a_radius_up.triggered.connect(lambda: self._adjust_brush_radius(+2))

        self.addAction(a_radius_down)
        self.addAction(a_radius_up)
        # Factory settings (brush, Linear and Banding options). Left alone: the
        # mode (the active tool), the preview stretch, and the eraser fill
        # (reset explicitly). Banding defaults match banding_blaster.DEFAULTS.
        self._factory = snapshot_controls(self, exclude=(
            self.rb_blemish, self.rb_linear, self.rb_banding, self.rb_eraser, self.rb_halo,
            self.eraser_fill, self.cb_autostretch, self.s_target_median, self.cb_linked,
            self._halo.panel))
        self.finished.connect(lambda _r=0: self._halo.shutdown())

    def _reset_to_factory(self):
        # A heal / blast worker disables the whole dialog, Reset with it.
        if self._erasing:
            return
        restore_controls(self._factory)
        _reset_eraser_fill(self.eraser_fill)
        self._halo.defaults()

    # # === SASpro Blaster shortcut fix v1 ===
    def event(self, e):
        """Claim Undo/Redo shortcuts before Qt's shortcut dispatch.

        The main SASpro window also has Ctrl+Z / Ctrl+Y registered,
        which produces an "Ambiguous shortcut overload" warning and
        prevents either handler from firing.  By accepting the
        ShortcutOverride event here whenever the dialog (or any
        child) has focus, we suppress the ambiguous dispatch and
        let the key fall through to keyPressEvent below.

        When the dialog is open but not focused, this method is
        never called for that key and the main window's Ctrl+Z
        works as usual.
        """
        try:
            if e.type() == QEvent.Type.ShortcutOverride:
                if (e.matches(QKeySequence.StandardKey.Undo) or
                        e.matches(QKeySequence.StandardKey.Redo)):
                    e.accept()
                    return True
        except Exception:
            pass
        return super().event(e)

    def keyPressEvent(self, e):
        """Handle the Undo/Redo keys that event() diverted here."""
        try:
            if e.matches(QKeySequence.StandardKey.Undo):
                if self.btn_undo.isEnabled():
                    self._undo_step()
                e.accept()
                return
            if e.matches(QKeySequence.StandardKey.Redo):
                if self.btn_redo.isEnabled():
                    self._redo_step()
                e.accept()
                return
        except Exception:
            pass
        super().keyPressEvent(e)

    def _update_undo_redo_buttons(self):
        try:
            self.btn_undo.setEnabled(len(self._undo) > 0)
            self.btn_redo.setEnabled(len(self._redo) > 0)
        except Exception:
            pass


    def _update_display_autostretch(self):
        """Rebuilds self._display from the current linear working image."""
        src = self._image  # linear data (HxWx3)
        if not self.cb_autostretch.isChecked():
            self._disp_params = None
            self._display = src.astype(np.float32, copy=False)
            self._refresh_pix()
            self._halo_display_changed()
            return

        tm = float(self.s_target_median.value())
        # Measured once and applied: the same numbers as stretch_color_image /
        # stretch_mono_image (no curves, no normalise), and the halo preview
        # patch goes through these same parameters, so it matches around it.
        if not self._orig_mono:
            # true color source
            params = display_stretch_params(src, tm, self.cb_linked.isChecked())
            disp = apply_display_stretch(src, params)
        else:
            # original was mono; channels in src are identical
            mono = src[..., 0]
            params = display_stretch_params(mono, tm, True)
            mono_st = apply_display_stretch(mono, params)
            disp = np.stack([mono_st]*3, axis=-1)
        self._disp_params = params

        self._display = disp.astype(np.float32, copy=False)
        self._refresh_pix()
        self._halo_display_changed()


    # ── Event filter for hover/click + wheel zoom
    def eventFilter(self, src, ev):
        et = ev.type()

        # ── Spacebar pan (app-wide events land here too) ─────────
        if et == QEvent.Type.KeyPress or et == QEvent.Type.KeyRelease:
            if self._handle_space_key(ev):
                return True
        elif et == QEvent.Type.WindowDeactivate or et == QEvent.Type.ApplicationDeactivate:
            # Alt-tabbing away swallows the KeyRelease; don't get stuck panning.
            self._end_space_pan()

        if src is self.view.viewport():
            # While Space is held, let QGraphicsView's ScrollHandDrag own the
            # mouse so a drag pans instead of healing / placing line endpoints.
            if self._space_pan and et in (QEvent.Type.MouseButtonPress,
                                          QEvent.Type.MouseButtonRelease,
                                          QEvent.Type.MouseButtonDblClick,
                                          QEvent.Type.MouseMove):
                return False

            # ── Linear Blaster mode ──────────────────────────────
            if getattr(self, "_mode", 0) == 1:
                if et == QEvent.Type.MouseButtonPress:
                    pos = self.view.mapToScene(ev.position().toPoint())
                    if ev.button() == Qt.MouseButton.LeftButton:
                        self._lin_left_press(pos); return True
                    if ev.button() == Qt.MouseButton.RightButton:
                        self._lin_right_press(); return True
                elif et == QEvent.Type.MouseButtonDblClick and ev.button() == Qt.MouseButton.LeftButton:
                    pos = self.view.mapToScene(ev.position().toPoint())
                    self._lin_double_click(pos); return True
                elif et == QEvent.Type.MouseMove:
                    pos = self.view.mapToScene(ev.position().toPoint())
                    self._lin_mouse_move(pos); return True
                elif et == QEvent.Type.MouseButtonRelease and ev.button() == Qt.MouseButton.LeftButton:
                    self._lin_drag = None; return True
                elif et == QEvent.Type.Wheel:
                    self._wheel_zoom(ev); self._lin_refresh(); return True
                return super().eventFilter(src, ev)

            # ── Banding Blaster mode ─ # === SASpro Blaster speedup v1 ===
            # Pan/zoom only; no click-to-heal.  ScrollHandDrag on the
            # view handles the actual panning.  We still intercept the
            # wheel so users get the same zoom behaviour as the other
            # modes.
            if getattr(self, "_mode", 0) == 2:
                if et == QEvent.Type.Wheel:
                    self._wheel_zoom(ev); return True
                return super().eventFilter(src, ev)

            # ── Halo Blaster mode: mark / drag the ellipse ───────
            if getattr(self, "_mode", 0) == 4:
                if et == QEvent.Type.MouseButtonPress and ev.button() == Qt.MouseButton.LeftButton:
                    self._halo.mouse_press(self.view.mapToScene(ev.position().toPoint()), ev.modifiers())
                    return True
                if et == QEvent.Type.MouseMove:
                    self._halo.mouse_move(self.view.mapToScene(ev.position().toPoint()), ev.modifiers(),
                                          bool(ev.buttons() & Qt.MouseButton.LeftButton))
                    return True
                if et == QEvent.Type.MouseButtonRelease and ev.button() == Qt.MouseButton.LeftButton:
                    self._halo.mouse_release()
                    return True
                if et == QEvent.Type.Wheel:
                    self._wheel_zoom(ev); return True
                return super().eventFilter(src, ev)

            # ── Eraser mode: press-drag paints the fill ──────────
            if getattr(self, "_mode", 0) == 3:
                if et == QEvent.Type.MouseMove:
                    pos = self.view.mapToScene(ev.position().toPoint())
                    self._place_brush_circle(pos)
                    if self._erasing:
                        if ev.buttons() & Qt.MouseButton.LeftButton:
                            self._erase_to(pos)
                        else:                   # the release went elsewhere
                            self._erase_end()
                    return True
                if et == QEvent.Type.MouseButtonPress and ev.button() == Qt.MouseButton.LeftButton:
                    self._erase_begin(self.view.mapToScene(ev.position().toPoint()))
                    return True
                if et == QEvent.Type.MouseButtonRelease and ev.button() == Qt.MouseButton.LeftButton:
                    self._erase_end()
                    return True
                if et == QEvent.Type.Wheel:
                    self._wheel_zoom(ev); return True
                return super().eventFilter(src, ev)

            # ── Blemish Blaster mode (original behavior) ─────────
            if et == QEvent.Type.MouseMove:
                self._place_brush_circle(self.view.mapToScene(ev.position().toPoint()))
            elif et == QEvent.Type.MouseButtonPress and ev.button() == Qt.MouseButton.LeftButton:
                pos = self.view.mapToScene(ev.position().toPoint())
                self._heal_at(pos)
                return True
            elif et == QEvent.Type.Wheel:
                self._wheel_zoom(ev)
                return True
        return super().eventFilter(src, ev)

    # ── Spacebar pan ──────────────────────────────────────────────
    def _handle_space_key(self, ev) -> bool:
        """Begin/end space-pan. Returns True if the key was consumed."""
        try:
            if ev.key() != Qt.Key.Key_Space or ev.isAutoRepeat():
                return False
            if not self.isActiveWindow():
                return False
            # Never steal Space from a field the user is typing into.
            fw = QApplication.focusWidget()
            if isinstance(fw, (QAbstractSpinBox, QLineEdit)):
                return False
            if ev.type() == QEvent.Type.KeyPress:
                self._begin_space_pan()
            else:
                self._end_space_pan()
            return True
        except Exception:
            return False

    def _begin_space_pan(self):
        if getattr(self, "_space_pan", False):
            return
        if getattr(self, "_erasing", False):
            self._erase_end()
        self._space_pan = True
        try:
            self._space_prev_drag = self.view.dragMode()
            self.view.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
            self.view.viewport().setCursor(Qt.CursorShape.OpenHandCursor)
            self._hide_brush_circle()
        except Exception:
            pass

    def _end_space_pan(self):
        if not getattr(self, "_space_pan", False):
            return
        self._space_pan = False
        try:
            prev = self._space_prev_drag
            self.view.setDragMode(prev if prev is not None
                                  else QGraphicsView.DragMode.NoDrag)
            self.view.viewport().unsetCursor()
        except Exception:
            pass
        self._space_prev_drag = None

    # ── Heal logic
    def _heal_at(self, scene_pos: QPointF):
        x, y = int(round(scene_pos.x())), int(round(scene_pos.y()))
        if not (0 <= x < self._image.shape[1] and 0 <= y < self._image.shape[0]):
            return
        radius  = int(self.s_radius.value())
        opacity = float(self.s_opacity.value()) / 100.0
        feather = float(self.s_feather.value()) / 100.0

        # Snapshot only the heal's box: heal_disc changes nothing beyond the
        # feather band's outer edge
        from setiastro.saspro.blemish_heal import outer_radius
        h, w = self._image.shape[:2]
        pad = outer_radius(radius, feather) + 2
        py0 = max(0, y - pad)
        px0 = max(0, x - pad)
        py1 = min(h, y + pad + 1)
        px1 = min(w, x + pad + 1)
        self._heal_pre_patch = (py0, px0, self._image[py0:py1, px0:px1].copy())

        chans = [0, 1, 2]
        worker = _BlemishWorker(self._image, x, y, radius, opacity, chans,
                                mono=self._orig_mono, feather=feather)
        # bound method: the connection dies with the dialog if it closes mid-heal
        worker.signals.finished.connect(self._on_heal_done)
        self.setEnabled(False)
        self._threadpool.start(worker)

    def _on_heal_done(self, result):
        if getattr(self, "_memory_released", False) or self._image is None:
            return
        pre_patch, self._heal_pre_patch = getattr(self, "_heal_pre_patch", None), None
        if result is not None and pre_patch is not None:
            y0, x0, patch = result
            ph, pw = patch.shape[:2]
            self._image[y0:y0 + ph, x0:x0 + pw] = patch
            self._undo.append(pre_patch)
            if len(self._undo) > 20:
                self._undo.pop(0)
            self._redo.clear()
            self._halo_image_changed()
            self._update_display_autostretch()
        self.setEnabled(True)
        self._update_undo_redo_buttons()

    # ── Linear Blaster ────────────────────────────────────────────
    def _mk_slider_spin(self, slider: QSlider, *, suffix: str = ""):
        """Create a QSpinBox two-way bound to an int slider."""
        sb = QSpinBox(self)
        sb.setRange(slider.minimum(), slider.maximum())
        sb.setValue(slider.value())
        if suffix:
            sb.setSuffix(suffix)
        sb.setButtonSymbols(QSpinBox.ButtonSymbols.UpDownArrows)
        sb.setFixedWidth(78)

        def _sld_to_sb(v):
            if sb.value() != v:
                sb.blockSignals(True); sb.setValue(v); sb.blockSignals(False)

        def _sb_to_sld(v):
            if slider.value() != v:
                slider.blockSignals(True); slider.setValue(v); slider.blockSignals(False)
                slider.valueChanged.emit(v)   # keep existing slider hooks firing

        slider.valueChanged.connect(_sld_to_sb)
        sb.valueChanged.connect(_sb_to_sld)
        return sb

    def _slider_spin_row(self, slider: QSlider, spin: QSpinBox) -> QWidget:
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(slider, 1)
        row.addWidget(spin, 0)
        w = QWidget(self)
        w.setLayout(row)
        return w

    def _on_mode_changed(self, *_):
        # 0 = Blemish, 1 = Linear, 2 = Banding, 3 = Eraser, 4 = Halo
        if self._erasing:
            self._erase_end()
        if self.rb_halo.isChecked():
            self._mode = 4
        elif self.rb_eraser.isChecked():
            self._mode = 3
        elif self.rb_banding.isChecked():
            self._mode = 2
        elif self.rb_linear.isChecked():
            self._mode = 1
        else:
            self._mode = 0
        lin = (self._mode == 1)
        band = (self._mode == 2)
        erase = (self._mode == 3)
        halo = (self._mode == 4)
        self.lbl_fill.setVisible(erase)
        self.eraser_fill.setVisible(erase)
        self._set_feather_visible(not band and not halo)
        for w in (self.lbl_radius, self._radius_row, self.lbl_opacity, self._opacity_row):
            if w is not None:
                w.setVisible(not halo)

        # Linear controls
        for lbl, fld in ((self.lbl_thickness, self._thickness_row),
                         (self.lbl_extent, self.ext_w)):
            lbl.setVisible(lin); fld.setVisible(lin)
        self.btn_blast_line.setVisible(lin)

        # Banding controls
        for w in (self.lbl_band_dir, self.band_dir_w,
                  self.lbl_band_amount, self.sb_band_amount,
                  self.cb_band_protect,
                  self.lbl_band_sigma, self.sb_band_sigma,
                  self.btn_blast_banding, self.lbl_band_credit):
            w.setVisible(band)
        if band:
            # Sigma follows the protect-highlights checkbox
            en = bool(self.cb_band_protect.isChecked())
            self.sb_band_sigma.setEnabled(en)
            self.lbl_band_sigma.setEnabled(en)

        # Blemish brush circle: only in blemish mode
        self._hide_brush_circle()
        try:
            self.lbl_bracket_help.setText(self._preview_hint())
        except Exception:
            pass
        self._lin_reset()
        # (the settings column re-measures itself once the rows have settled)
        self._halo.set_active(halo)

        # # === SASpro Blaster speedup v1 ===: swap the view drag mode so banding mode
        # gets click-drag panning; other modes handle events directly.
        try:
            from PyQt6.QtWidgets import QGraphicsView
            if band:
                self.view.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
            else:
                self.view.setDragMode(QGraphicsView.DragMode.NoDrag)
        except Exception:
            pass

    def _set_feather_visible(self, on: bool):
        for w in (self.lbl_feather, self._feather_row):
            if w is not None:
                w.setVisible(bool(on))

    def _preview_hint(self) -> str:
        """What to do on the preview in the current mode (the line under Zoom)."""
        mode = getattr(self, "_mode", 0)
        if mode == 1:
            return self.tr(
                "On the preview: click both ends of the trail, drag the green dot to "
                "bend the line, then click Blast Line. Right-click removes the last "
                "point. Wheel zooms; hold Space and drag to pan.")
        if mode == 2:
            return self.tr(
                "Click Blast Banding to fix the whole image. Drag the preview to pan; "
                "the wheel zooms.")
        if mode == 3:
            return self.tr(
                "On the preview: press and drag to paint the fill. Brush size: [ and ]. "
                "Wheel zooms; hold Space and drag to pan.")
        if mode == 4:
            return self.tr(
                "On the preview: drag an ellipse around a halo. Drag the square handles to "
                "size and rotate it (Shift keeps the angle), the amber marker to move the "
                "star, and inside the ellipse to move it. Wheel zooms; hold Space and drag "
                "to pan.")
        return self.tr(
            "On the preview: click a defect to heal it. Brush size: [ and ]. "
            "Wheel zooms; hold Space and drag to pan.")

    def _blast_banding(self):
        """Kick off a _BandingWorker with the current UI settings."""
        amount = float(self.sb_band_amount.value())
        protect = bool(self.cb_band_protect.isChecked())
        sigma = float(self.sb_band_sigma.value())
        direction = "vertical" if self.rb_band_vert.isChecked() else "horizontal"

        # No-op if amount is essentially zero — don't burn CPU or an
        # undo slot on it.
        if amount <= 0.0:
            return

        # Snapshot whole image for undo (banding touches every pixel).
        pre_patch = (0, 0, self._image.copy())

        # Channels: honor the same convention as Linear — all 3.
        chans = [0, 1, 2]
        worker = _BandingWorker(
            self._image,
            amount=amount,
            protect_highlights=protect,
            sigma=sigma,
            direction=direction,
            channels_to_process=chans,
        )
        worker.signals.finished.connect(
            lambda corrected: self._on_worker_done(corrected, pre_patch))
        self.setEnabled(False)
        self._threadpool.start(worker)

    def _lin_handle_r(self) -> float:
        # scene-space grab radius; scaled by zoom so it stays clickable zoomed out
        return max(4.0, 8.0 / max(getattr(self, "_zoom", 1.0), 1e-3))

    def _lin_clamp_pt(self, pos: QPointF) -> QPointF:
        h, w = self._image.shape[:2]
        return QPointF(float(min(max(pos.x(), 0), w - 1)),
                       float(min(max(pos.y(), 0), h - 1)))

    def _lin_hit_handle(self, pos: QPointF):
        r = self._lin_handle_r() * 1.6
        # mid (bend) handle first so it's grabbable even near an endpoint
        if self._lin_mid is not None and len(self._lin_pts) == 2:
            if math.hypot(pos.x() - self._lin_mid.x(), pos.y() - self._lin_mid.y()) <= r:
                return 2
        for k, p in enumerate(self._lin_pts):
            if math.hypot(pos.x() - p.x(), pos.y() - p.y()) <= r:
                return k
        return None

    def _lin_left_press(self, pos: QPointF):
        hit = self._lin_hit_handle(pos)
        if hit is not None:
            self._lin_drag = hit
        elif len(self._lin_pts) < 2:
            self._lin_pts.append(self._lin_clamp_pt(pos))
            self._lin_drag = None
            if len(self._lin_pts) == 2:
                a, b = self._lin_pts
                self._lin_mid = QPointF(0.5 * (a.x() + b.x()), 0.5 * (a.y() + b.y()))
        self._lin_refresh()

    def _lin_right_press(self):
        if self._lin_pts:
            self._lin_pts.pop()
            self._lin_drag = None
            if len(self._lin_pts) < 2:
                self._lin_mid = None
        self._lin_refresh()

    def _lin_double_click(self, pos: QPointF):
        # double-click the mid handle to straighten the line
        if self._lin_mid is not None and len(self._lin_pts) == 2:
            r = self._lin_handle_r() * 1.6
            if math.hypot(pos.x() - self._lin_mid.x(), pos.y() - self._lin_mid.y()) <= r:
                a, b = self._lin_pts
                self._lin_mid = QPointF(0.5 * (a.x() + b.x()), 0.5 * (a.y() + b.y()))
                self._lin_refresh()

    def _lin_mouse_move(self, pos: QPointF):
        if self._lin_drag == 2 and self._lin_mid is not None:
            self._lin_mid = self._lin_clamp_pt(pos)
            self._lin_refresh()
        elif self._lin_drag is not None and self._lin_drag < len(self._lin_pts):
            self._lin_pts[self._lin_drag] = self._lin_clamp_pt(pos)
            self._lin_refresh()
        elif len(self._lin_pts) == 1:
            self._lin_refresh(cursor=pos)

    def _lin_bend(self) -> bool:
        if self._lin_mid is None or len(self._lin_pts) != 2:
            return False
        a, b = self._lin_pts
        mx, my = 0.5 * (a.x() + b.x()), 0.5 * (a.y() + b.y())
        return math.hypot(self._lin_mid.x() - mx, self._lin_mid.y() - my) > 0.5

    def _lin_ray_exit(self, px, py, dx, dy):
        h, w = self._image.shape[:2]
        L = math.hypot(dx, dy)
        if L < 1e-9:
            return None
        ux, uy = dx / L, dy / L
        ts = []
        if abs(ux) > 1e-9:
            for xb in (0.0, w - 1.0):
                t = (xb - px) / ux
                if t > 1e-6 and -1.0 <= (py + t * uy) <= h:
                    ts.append(t)
        if abs(uy) > 1e-9:
            for yb in (0.0, h - 1.0):
                t = (yb - py) / uy
                if t > 1e-6 and -1.0 <= (px + t * ux) <= w:
                    ts.append(t)
        if not ts:
            return None
        t = min(ts)
        return (px + t * ux, py + t * uy)

    def _lin_center_path(self, cursor: QPointF | None = None):
        from PyQt6.QtGui import QPainterPath
        path = QPainterPath()
        n = len(self._lin_pts)
        full = self.rb_extent_full.isChecked()
        if n == 2:
            a, b = self._lin_pts
            ax, ay, bx, by = a.x(), a.y(), b.x(), b.y()
            if self._lin_bend():
                mcx = 2.0 * self._lin_mid.x() - 0.5 * (ax + bx)
                mcy = 2.0 * self._lin_mid.y() - 0.5 * (ay + by)
                start = (ax, ay)
                if full:
                    eA = self._lin_ray_exit(ax, ay, -(mcx - ax), -(mcy - ay))
                    if eA is not None:
                        start = eA
                path.moveTo(start[0], start[1])
                if start != (ax, ay):
                    path.lineTo(ax, ay)
                path.quadTo(mcx, mcy, bx, by)
                if full:
                    eB = self._lin_ray_exit(bx, by, bx - mcx, by - mcy)
                    if eB is not None:
                        path.lineTo(eB[0], eB[1])
            else:
                if full:
                    eA = self._lin_ray_exit(ax, ay, ax - bx, ay - by)
                    eB = self._lin_ray_exit(bx, by, bx - ax, by - ay)
                    sx, sy = eA if eA is not None else (ax, ay)
                    ex, ey = eB if eB is not None else (bx, by)
                    path.moveTo(sx, sy); path.lineTo(ex, ey)
                else:
                    path.moveTo(ax, ay); path.lineTo(bx, by)
        elif n == 1 and cursor is not None:
            a = self._lin_pts[0]
            path.moveTo(a.x(), a.y()); path.lineTo(cursor.x(), cursor.y())
        return path

    def _lin_refresh(self, cursor: QPointF | None = None):
        hr = self._lin_handle_r()
        for k, hnd in enumerate(self._lin_handles):
            if k < len(self._lin_pts):
                p = self._lin_pts[k]
                hnd.setRect(p.x() - hr, p.y() - hr, 2 * hr, 2 * hr)
                hnd.setVisible(True)
            else:
                hnd.setVisible(False)

        if self._lin_mid is not None and len(self._lin_pts) == 2:
            self._lin_mid_handle.setRect(self._lin_mid.x() - hr, self._lin_mid.y() - hr,
                                         2 * hr, 2 * hr)
            self._lin_mid_handle.setVisible(True)
        else:
            self._lin_mid_handle.setVisible(False)

        path = self._lin_center_path(cursor=cursor)
        if path.elementCount() > 0:
            self._lin_line.setPath(path)
            self._lin_line.setVisible(True)
        else:
            self._lin_line.setVisible(False)
        self._lin_ext.setVisible(False)   # extent is shown by the centerline itself now

        self._lin_update_band(cursor=cursor)
        self.btn_blast_line.setEnabled(self._mode == 1 and len(self._lin_pts) == 2)

    def _lin_update_band(self, cursor: QPointF | None = None):
        """Outline the exact blast region by stroking the centerline at the
        current thickness with round caps — straight, bent, or full-line alike."""
        from PyQt6.QtGui import QPainterPathStroker
        path = self._lin_center_path(cursor=cursor)
        if path.elementCount() == 0:
            self._lin_band.setVisible(False)
            return
        stroker = QPainterPathStroker()
        stroker.setWidth(max(1.0, float(self.s_thickness.value())))
        stroker.setCapStyle(Qt.PenCapStyle.RoundCap)
        stroker.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        self._lin_band.setPath(stroker.createStroke(path))
        self._lin_band.setVisible(True)

    def _lin_reset(self):
        self._lin_pts = []
        self._lin_mid = None
        self._lin_drag = None
        self._lin_line.setVisible(False)
        self._lin_ext.setVisible(False)
        self._lin_band.setVisible(False)
        self._lin_mid_handle.setVisible(False)
        for hnd in self._lin_handles:
            hnd.setVisible(False)
        self.btn_blast_line.setEnabled(False)

    def _blast_line(self):
        if len(self._lin_pts) != 2:
            return
        h, w = self._image.shape[:2]
        p0, p1 = self._lin_pts[0], self._lin_pts[1]
        x0 = int(round(min(max(p0.x(), 0), w - 1))); y0 = int(round(min(max(p0.y(), 0), h - 1)))
        x1 = int(round(min(max(p1.x(), 0), w - 1))); y1 = int(round(min(max(p1.y(), 0), h - 1)))
        thickness = int(self.s_thickness.value())
        feather   = float(self.s_feather.value()) / 100.0
        opacity   = float(self.s_opacity.value()) / 100.0
        full_line = self.rb_extent_full.isChecked()
        mid = None
        if self._lin_bend() and self._lin_mid is not None:
            mid = (float(self._lin_mid.x()), float(self._lin_mid.y()))

        # a line can span the frame, so snapshot the whole image for undo
        pre_patch = (0, 0, self._image.copy())

        chans = [0, 1, 2]
        worker = _LineDefectWorker(self._image, (x0, y0), (x1, y1), mid,
                                   thickness, feather, opacity, chans, full_line)
        worker.signals.finished.connect(lambda corrected: self._on_line_done(corrected, pre_patch))
        self.setEnabled(False)
        self._threadpool.start(worker)

    def _on_line_done(self, corrected: np.ndarray, pre_patch: tuple):
        self._on_worker_done(corrected, pre_patch)
        self._lin_reset()

    # ── Eraser ────────────────────────────────────────────────────
    # Painted in place on the GUI thread (a dab is a small blend, no worker),
    # into the working image and the preview, like the Clone Stamp's brush.
    def _erase_begin(self, pos: QPointF):
        if self._image is None:
            return
        x, y = int(round(pos.x())), int(round(pos.y()))
        if not (0 <= x < self._image.shape[1] and 0 <= y < self._image.shape[0]):
            return
        self._erase_fill = self.eraser_fill.fill()
        self._erase_fill_disp = display_fill(self._image, self._display, self._erase_fill,
                                             linked=self._orig_mono or self.cb_linked.isChecked())
        self._erase_tiles = StrokeTiles(self._image)
        self._erasing = True
        self._erase_last = (float(pos.x()), float(pos.y()))
        self._erase_to(pos)

    def _erase_to(self, pos: QPointF):
        if not self._erasing or self._image is None:
            return
        x1, y1 = float(pos.x()), float(pos.y())
        x0, y0 = self._erase_last
        dx, dy = x1 - x0, y1 - y0
        radius  = int(self.s_radius.value())
        feather = float(self.s_feather.value()) / 100.0
        opacity = float(self.s_opacity.value()) / 100.0
        spacing = max(1.0, radius * 0.25)          # the Clone Stamp's dab spacing
        steps = max(1, int(math.hypot(dx, dy) / spacing))
        key = (radius, feather)
        if getattr(self, "_erase_mask_key", None) != key:
            self._erase_mask_key, self._erase_mask = key, _circle_mask(radius, feather)
        mask = self._erase_mask
        h, w = self._image.shape[:2]
        disp = self._display if self._display is not self._image else None
        for i in range(1, steps + 1):
            t = i / steps
            tx, ty = int(round(x0 + dx * t)), int(round(y0 + dy * t))
            if not (0 <= tx < w and 0 <= ty < h):
                continue
            self._erase_tiles.touch(tx, ty, radius)
            fill_dab_inplace(self._image, tx, ty, self._erase_fill, mask, radius, opacity)
            if disp is not None:
                fill_dab_inplace(disp, tx, ty, self._erase_fill_disp, mask, radius, opacity)
        self._erase_last = (x1, y1)
        if not self._erase_refresh.isActive():
            self._erase_refresh.start(33)

    def _erase_end(self):
        if not self._erasing:
            return
        self._erasing = False
        self._erase_last = None
        tiles, self._erase_tiles = self._erase_tiles, None
        if tiles is not None and tiles.patches:
            self._undo.append(tiles.patches)       # one stroke = one undo entry
            if len(self._undo) > 20:
                self._undo.pop(0)
            self._redo.clear()
            self._update_undo_redo_buttons()
            self._halo_image_changed()
        self._erase_refresh.stop()
        self._erase_show()

    def _erase_show(self):
        if self._display is None:                  # closed: buffers released
            return
        self._refresh_pix()

    def _push_undo(self, entry):
        """One undo step: a (y0, x0, pixels) patch or a list of them."""
        self._undo.append(entry)
        if len(self._undo) > 20:
            self._undo.pop(0)
        self._redo.clear()
        self._update_undo_redo_buttons()

    # ── Halo Blaster mode hooks (halo_blaster.HaloBlasterMode) ────
    def _halo_image_changed(self):
        h = getattr(self, "_halo", None)
        if h is not None:
            h.image_changed()

    def _halo_display_changed(self):
        h = getattr(self, "_halo", None)
        if h is not None:
            h.display_changed()

    def _halo_overlay_changed(self):
        h = getattr(self, "_halo", None)
        if h is not None and getattr(self, "_mode", 0) == 4:
            h.overlay_changed()

    def _on_worker_done(self, corrected: np.ndarray, pre_patch: tuple):
        self._undo.append(pre_patch)
        if len(self._undo) > 20:
            self._undo.pop(0)
        self._redo.clear()
        self._image = corrected.astype(np.float32, copy=False)
        self._display = self._image.copy()
        self._halo_image_changed()
        self._update_display_autostretch()
        self.setEnabled(True)
        self._update_undo_redo_buttons()

    # ── Zoom
    # ── Zoom
    def _wheel_zoom(self, ev: QWheelEvent):
        """
        Mouse wheel / trackpad zoom.
        Supports both plain wheel and Ctrl+wheel.
        Zooms around the cursor position in the view.
        """
        old_scene_pos = self.view.mapToScene(ev.position().toPoint())

        # Prefer smooth trackpad deltas when available
        dy = ev.pixelDelta().y()
        if dy != 0:
            abs_dy = abs(dy)
            ctrl_down = bool(ev.modifiers() & Qt.KeyboardModifier.ControlModifier)

            if abs_dy <= 3:
                base_factor = 1.012 if ctrl_down else 1.010
            elif abs_dy <= 10:
                base_factor = 1.025 if ctrl_down else 1.020
            else:
                base_factor = 1.040 if ctrl_down else 1.030

            factor = base_factor if dy > 0 else 1.0 / base_factor
        else:
            dy = ev.angleDelta().y()
            if dy == 0:
                ev.accept()
                return

            ctrl_down = bool(ev.modifiers() & Qt.KeyboardModifier.ControlModifier)
            step = 1.25 if ctrl_down else 1.15
            factor = step if dy > 0 else 1.0 / step

        new_zoom = max(0.05, min(4.0, self._zoom * factor))
        if abs(new_zoom - self._zoom) < 1e-6:
            ev.accept()
            return

        self._set_zoom(new_zoom)

        # Keep the point under the cursor anchored after zoom
        new_scene_pos = self.view.mapToScene(ev.position().toPoint())
        delta = new_scene_pos - old_scene_pos

        hsb = self.view.horizontalScrollBar()
        vsb = self.view.verticalScrollBar()
        hsb.setValue(int(round(hsb.value() + delta.x() * self._zoom)))
        vsb.setValue(int(round(vsb.value() + delta.y() * self._zoom)))

        ev.accept()


    def _set_zoom(self, z: float):
        """Clamp and apply zoom to the graphics view."""
        z = float(max(0.05, min(4.0, z)))
        if abs(z - self._zoom) < 1e-4:
            return
        self._zoom = z
        self.view.resetTransform()
        self.view.scale(self._zoom, self._zoom)
        self._halo_overlay_changed()

    def _fit_view(self):
        """Fit the image nicely into the view without drifting."""
        if self.pix is None or self.pix.pixmap().isNull():
            return

        # Make sure the scene rect matches the pixmap bounds
        br = self.pix.boundingRect()
        if br.isNull():
            return
        self.scene.setSceneRect(br)

        # Reset any old transform and let QGraphicsView handle the fit
        self.view.resetTransform()
        self.view.fitInView(br, Qt.AspectRatioMode.KeepAspectRatio)

        # Track the resulting uniform scale as our current zoom
        t = self.view.transform()
        self._zoom = t.m11()
        self._halo_overlay_changed()

    # ── Undo/Redo
    def _swap_patches(self, entry):
        """Put an undo/redo entry's pixels back; returns the entry that reverses it.
        An entry is one (y0, x0, pixels) patch, or a list of them (an eraser
        stroke's tiles)."""
        patches = entry if isinstance(entry, list) else [entry]
        back = []
        for py0, px0, pix in patches:
            ph, pw = pix.shape[:2]
            back.append((py0, px0, self._image[py0:py0 + ph, px0:px0 + pw].copy()))
            self._image[py0:py0 + ph, px0:px0 + pw] = pix
        return back if isinstance(entry, list) else back[0]

    def _undo_step(self):
        if not self._undo or self._erasing:
            return
        self._redo.append(self._swap_patches(self._undo.pop()))
        self._display = self._image.copy()
        self._halo_image_changed()
        self._update_display_autostretch()
        self._update_undo_redo_buttons()

    def _redo_step(self):
        if not self._redo or self._erasing:
            return
        self._undo.append(self._swap_patches(self._redo.pop()))
        self._display = self._image.copy()
        self._halo_image_changed()
        self._update_display_autostretch()
        self._update_undo_redo_buttons()

    def _adjust_brush_radius(self, delta: int):
        """Increase/decrease blemish radius from keyboard shortcuts."""
        try:
            cur = int(self.s_radius.value())
            new_val = max(self.s_radius.minimum(), min(self.s_radius.maximum(), cur + int(delta)))
            if new_val != cur:
                self.s_radius.setValue(new_val)
                self._update_brush_circle_from_cursor()
        except Exception:
            pass

    def _update_brush_circle_from_cursor(self):
        """Refresh the preview circle at the current mouse position."""
        try:
            vp = self.view.viewport()
            global_pos = vp.mapFromGlobal(self.cursor().pos())
            if not vp.rect().contains(global_pos):
                return
            self._place_brush_circle(self.view.mapToScene(global_pos))
        except Exception:
            pass

    def _place_brush_circle(self, pos: QPointF):
        """Red circle = the brush.  In Blemish mode a fainter dotted circle
        marks where the feather band ends (the heal changes nothing past it)."""
        r = int(self.s_radius.value())
        self.circle.setRect(pos.x() - r, pos.y() - r, 2 * r, 2 * r)
        self.circle.setVisible(True)
        R = r
        if getattr(self, "_mode", 0) == 0:
            from setiastro.saspro.blemish_heal import outer_radius
            R = outer_radius(r, float(self.s_feather.value()) / 100.0)
        if R > r:
            self.circle_outer.setRect(pos.x() - R, pos.y() - R, 2 * R, 2 * R)
        self.circle_outer.setVisible(R > r)

    def _hide_brush_circle(self):
        self.circle.setVisible(False)
        self.circle_outer.setVisible(False)

    # ── Commit back to the document
    def _commit_to_doc(self):
        # Halo live preview is an overlay only — without Blast Halo the working
        # image is unchanged and Apply would silently write the original.
        h = getattr(self, "_halo", None)
        if (h is not None and getattr(self, "_mode", 0) == 4
                and h.has_unblasted_halo()):
            if getattr(h, "_busy", False):
                QMessageBox.information(self, self.tr("Blemish Blaster"), self.tr(
                    "A halo blast is still running. Wait for it to finish, then Apply."))
                return
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Warning)
            box.setWindowTitle(self.tr("Halo not blasted"))
            box.setText(self.tr(
                "A halo is marked but has not been blasted into the working image."))
            box.setInformativeText(self.tr(
                "Live preview only overlays the correction. "
                "⚡ Blast Halo writes it into the image; Apply to Document then "
                "saves that image back.\n\n"
                "Blast & Apply does both. Apply without blasting keeps the "
                "working image as it is (the halo stays)."))
            blast_btn = box.addButton(self.tr("Blast && Apply"),  # && = a literal & on a button
                                      QMessageBox.ButtonRole.AcceptRole)
            skip_btn = box.addButton(self.tr("Apply without blasting"),
                                     QMessageBox.ButtonRole.DestructiveRole)
            box.addButton(QMessageBox.StandardButton.Cancel)
            box.exec()
            clicked = box.clickedButton()
            if clicked is None or clicked not in (blast_btn, skip_btn):
                return
            if clicked is blast_btn:
                self.setCursor(Qt.CursorShape.WaitCursor)
                try:
                    ok, err = h.blast_into_image_sync()
                finally:
                    self.unsetCursor()
                if not ok:
                    QMessageBox.critical(
                        self, self.tr("Halo Blaster"),
                        self.tr("Failed to blast the halo:\n{0}").format(err))
                    return

        # convert back to original channels if needed
        out = self._image
        if self._orig_mono:
            # collapse to single channel
            mono = np.mean(out, axis=2, dtype=np.float32)
            if len(self._orig_shape) == 3 and self._orig_shape[2] == 1:
                mono = mono[:, :, None]
            out = mono.astype(np.float32, copy=False)
        else:
            # ensure 3 channels
            if out.ndim == 2:
                out = np.repeat(out[:, :, None], 3, axis=2)
            elif out.ndim == 3 and out.shape[2] >= 3:
                out = out[:, :, :3]

        out = np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)

        # Try common doc APIs
        applied = False
        try:
            if hasattr(self._doc, "set_image"):
                self._doc.set_image(out, step_name="Blemish Blaster"); applied = True
            elif hasattr(self._doc, "image"):
                self._doc.image = out; applied = True
        except Exception as e:
            QMessageBox.critical(self, self.tr("Blemish Blaster"), self.tr("Failed to write to document:\n{0}").format(e))
            return

        if applied and hasattr(self.parent(), "_refresh_active_view"):
            try: self.parent()._refresh_active_view()
            except Exception as e:
                import logging
                logging.debug(f"Exception suppressed: {type(e).__name__}: {e}")

        try:
            self._save_window_geometry()
        except Exception:
            pass
        self.accept()

    # ── display helpers
    def _np_to_qpix(self, img: np.ndarray) -> QPixmap:
        arr = np.ascontiguousarray(np.clip(img * 255.0, 0, 255).astype(np.uint8))
        if arr.ndim == 2:
            h, w = arr.shape
            arr = np.repeat(arr[:, :, None], 3, axis=2)
            qimg = QImage(arr.data, w, h, 3*w, QImage.Format.Format_RGB888)
        else:
            h, w, _ = arr.shape
            qimg = QImage(arr.data, w, h, 3*w, QImage.Format.Format_RGB888)
        return QPixmap.fromImage(qimg)

    def _refresh_pix(self):
        self.pix.setPixmap(self._np_to_qpix(self._display))
        self._hide_brush_circle()

        if not getattr(self, "_did_initial_fit", False):
            self._did_initial_fit = True
            QTimer.singleShot(0, self._fit_view)

    def _restore_window_geometry(self):
        try:
            s = QSettings()
            g = s.value("blemish_blaster/window_geometry", None)
            if g is not None:
                self.restoreGeometry(g)
        except Exception:
            pass

    def _save_window_geometry(self):
        try:
            s = QSettings()
            s.setValue("blemish_blaster/window_geometry", self.saveGeometry())
        except Exception:
            pass

    def showEvent(self, ev):
        super().showEvent(ev)

        if not getattr(self, "_geom_restored", False):
            self._geom_restored = True

            def _after_restore_refit():
                self._restore_window_geometry()
                # after geometry restore, viewport changes → refit
                self._fit_view()

            QTimer.singleShot(0, _after_restore_refit)
            return

        # Normal shows: optional safety refit if you want
        QTimer.singleShot(0, self._fit_view)        

    def closeEvent(self, ev):
        try:
            self._end_space_pan()
            QApplication.instance().removeEventFilter(self)
        except Exception:
            pass
        try:
            self._save_window_geometry()
        except Exception:
            pass
        try:
            self._release_memory()
        except Exception:
            pass
        super().closeEvent(ev)

    def _release_memory(self):
        """Drop working buffers / preview pixmap so RAM can be reclaimed on close."""
        if getattr(self, "_memory_released", False):
            return
        self._memory_released = True
        try:
            self._halo.shutdown()
        except Exception:
            pass

        try:
            self._erase_refresh.stop()
        except Exception:
            pass
        self._erasing = False
        self._erase_tiles = None
        self._image = None
        self._display = None
        self._doc = None
        try:
            self._undo.clear()
        except Exception:
            self._undo = []
        try:
            self._redo.clear()
        except Exception:
            self._redo = []

        # QPixmap on the scene item is often larger than the numpy buffers.
        try:
            self.pix.setPixmap(QPixmap())
        except Exception:
            pass
        try:
            self.scene.clear()
        except Exception:
            pass

        try:
            from PyQt6.QtGui import QPixmapCache
            QPixmapCache.clear()
        except Exception:
            pass
        try:
            import gc
            gc.collect()
        except Exception:
            pass
        try:
            import sys
            if sys.platform.startswith("linux"):
                import ctypes
                ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass