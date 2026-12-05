#saspro/curve_editor_pro.py
# ============================================================
#  Curves Editor  (curve_editor_pro.py)
#  Part of Seti Astro Suite Pro
#  Copyright © 2026 Franklin Marek  |  www.setiastro.com
#  All rights reserved.
# ============================================================
from __future__ import annotations
import numpy as np

from PyQt6.QtCore import (Qt, QThread, pyqtSignal, QEvent, QPointF, QPoint, QTimer,
                          QSettings, QByteArray, QRectF, QSize)
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QScrollArea, QLineEdit,
    QWidget, QMessageBox, QRadioButton, QButtonGroup, QToolButton, QInputDialog, QMenu,
    QSizePolicy, QCheckBox, QScrollBar, QDoubleSpinBox
)
from PyQt6.QtGui import (
    QPixmap, QImage, QWheelEvent, QPainter, QPainterPath, QPen, QColor, QBrush,
    QIcon, QKeyEvent, QCursor, QFont, QLinearGradient
)
from setiastro.saspro.widgets.themed_buttons import themed_toolbtn
from setiastro.saspro.widgets.factory_reset import snapshot_controls, restore_controls
from setiastro.saspro.widgets.theme_colors import soft_text
from setiastro.saspro.widgets.guide_hint import point_at

from setiastro.saspro.widgets.image_utils import float_to_qimage_rgb8 as _float_to_qimage_rgb8

from setiastro.saspro.curves_preset import (
    list_custom_presets, save_custom_preset, _points_norm_to_scene, _norm_mode,
    _shape_points_norm, open_curves_with_preset, _lut_from_preset
)
from PyQt6.QtWidgets import QFrame
from scipy.interpolate import PchipInterpolator
from setiastro.saspro.curves_preset import _sanitize_scene_points, _norm_mode
from setiastro.saspro.histogram_transform_pro import HistogramWidget

try:
    from setiastro.saspro.legacy.numba_utils import (
        apply_lut_gray          as _nb_apply_lut_gray,
        apply_lut_color         as _nb_apply_lut_color,
        apply_lut_mono_inplace  as _nb_apply_lut_mono_inplace,
        apply_lut_color_inplace as _nb_apply_lut_color_inplace,
        rgb_to_xyz_numba, xyz_to_rgb_numba,
        xyz_to_lab_numba, lab_to_xyz_numba,
        rgb_to_hsv_numba, hsv_to_rgb_numba,
    )
    _HAS_NUMBA = True
except Exception:
    _HAS_NUMBA = False


def _compute_hist_rgb(img01: np.ndarray) -> dict:
    from setiastro.saspro.histogram_transform_pro import _ensure_rgb01, _rgb_to_luma
    a = _ensure_rgb01(img01)
    out = {}
    for key, idx in (("R", 0), ("G", 1), ("B", 2)):
        hist, _ = np.histogram(a[..., idx].ravel(), bins=256, range=(0.0, 1.0))
        out[key] = hist.astype(np.int64)
    Y = _rgb_to_luma(a)
    hist, _ = np.histogram(Y.ravel(), bins=256, range=(0.0, 1.0))
    out["L"] = hist.astype(np.int64)
    return out


def _warm_numba_once():
    if not _HAS_NUMBA:
        return
    dummy = np.zeros((2, 2), np.float32)
    lut   = np.linspace(0, 1, 16).astype(np.float32)
    try:
        _nb_apply_lut_mono_inplace(dummy, lut)
    except Exception:
        pass


# ─────────────────────────────────────────────────────────────
# Native-paint curve editor  (replaces QGraphicsView version)
# ─────────────────────────────────────────────────────────────

class CurveEditor(QWidget):
    """
    PCHIP curve editor drawn with QPainter.

    Public API is identical to the old QGraphicsView version so
    CurvesDialogPro requires zero changes.

    Points are stored as [(x, y)] in *scene* space [0..360] with
    Y increasing downward (matches the old convention: bottom-left
    is black, top-right is white).

    Endpoints:  index 0 (black/bottom-left) and -1 (white/top-right).
                They can slide along their respective edges.
    Controls:   everything in between — freely draggable, right-click
                or double-click to delete.
    """

    # ── constants ────────────────────────────────────────────
    # ── signals ──────────────────────────────────────────────
    pointSelected    = pyqtSignal(float, float, bool, bool)  # x, y (0..1), is_black, is_white
    selectionCleared = pyqtSignal()

    _PAD   = (38, 12, 12, 28)   # left, top, right, bottom
    _SZ    = 360                 # logical scene size
    _STEPS = 512                 # spline sample count for painting
    _HIT_R = 10                  # hit-test radius (px)

    def __init__(self, parent=None):
        super().__init__(parent)
        # Resizable: the painter and hit-testing map scene->pixels through
        # _plot_rect() (derived from width()/height()), so the canvas scales
        # cleanly. Keep a sane floor; let it grow to fill whatever room it's
        # given — especially when the panel is popped out into its own window.
        self.setMinimumSize(380, 380)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)

        # Public callbacks (same as old version)
        self.preview_callback   = None
        self.symmetry_callback  = None

        # Points: list of [x, y] in scene space [0..360 × 0..360]
        # index 0 = black endpoint, index -1 = white endpoint
        self._pts: list[list[float]] = []
        self._drag_idx: int | None   = None
        self._hover_idx: int | None  = None
        self._sel_idx: int | None    = None

        # Spline state
        self.curve_function: PchipInterpolator | None = None
        self.curve_points:   list[tuple[float, float]] = []

        # Overlay curves from inactive channels {key: [(x,y) scene]}
        self._overlays: dict[str, list[tuple[float, float]]] = {}
        self._overlay_active_key: str = ""

        # Symmetry / inflection line (scene X, or None)
        self._sym_x: float | None = None

        # Value-indicator lines  {key: value_in_01}
        self._val_lines: dict[str, float | None] = {}

        # CDF (unused by canvas but kept for compat)
        self._cdf = None
        self._cdf_bins = 1024
        self._cdf_total = 0

        self._init_default_points()
        _warm_numba_once()

    # ── geometry helpers ─────────────────────────────────────

    def _plot_rect(self) -> QRectF:
        pl, pt, pr, pb = self._PAD
        return QRectF(pl, pt,
                      self.width()  - pl - pr,
                      self.height() - pt - pb)

    def _to_px(self, sx: float, sy: float) -> QPointF:
        """Scene coords [0..360] → widget pixel coords."""
        r = self._plot_rect()
        x = r.left() + (sx / self._SZ) * r.width()
        y = r.top()  + (sy / self._SZ) * r.height()   # Y down = dark at bottom
        return QPointF(x, y)

    def _from_px(self, px: QPointF) -> tuple[float, float]:
        """Widget pixel → scene coords, clamped to [0..360]."""
        r = self._plot_rect()
        sx = (px.x() - r.left()) / r.width()  * self._SZ
        sy = (px.y() - r.top())  / r.height() * self._SZ
        return float(np.clip(sx, 0, self._SZ)), float(np.clip(sy, 0, self._SZ))

    def _hit_test(self, pos: QPointF, cycle: bool = False) -> int | None:
        # Collect every point within the hit radius, nearest first.
        cands = []
        for i, (sx, sy) in enumerate(self._pts):
            d = (self._to_px(sx, sy) - pos).manhattanLength()
            if d <= self._HIT_R:
                cands.append((d, i))
        if not cands:
            return None
        cands.sort(key=lambda t: t[0])
        ids = [i for _, i in cands]
        # Re-clicking a spot where points overlap cycles to the next one, so a
        # point buried under another (e.g. an endpoint shoved into a corner
        # underneath the opposite endpoint) is still reachable on a 2nd click.
        if cycle and len(ids) > 1 and self._sel_idx in ids:
            return ids[(ids.index(self._sel_idx) + 1) % len(ids)]
        return ids[0]

    # -- normalized-coordinate helpers (0..1, Y up) -----------
    def _to_norm(self, sx: float, sy: float) -> tuple[float, float]:
        return sx / self._SZ, 1.0 - sy / self._SZ

    def _from_norm(self, xn: float, yn: float) -> tuple[float, float]:
        return float(xn) * self._SZ, (1.0 - float(yn)) * self._SZ

    # -- point selection (drives the dialog's X/Y spin boxes) --
    def _emit_selection(self):
        i = self._sel_idx
        if i is None or not (0 <= i < len(self._pts)):
            self.selectionCleared.emit()
            return
        sx, sy = self._pts[i]
        xn, yn = self._to_norm(sx, sy)
        self.pointSelected.emit(xn, yn, i == 0, i == len(self._pts) - 1)

    def _clear_selection(self):
        self._sel_idx = None
        self.selectionCleared.emit()

    def selected_index(self):
        return self._sel_idx

    def _delete_interior(self, idx):
        """Delete an interior control point (endpoints are never removed)."""
        if idx is None or not (0 < idx < len(self._pts) - 1):
            return
        self._pts.pop(idx)
        self._hover_idx = None
        if self._sel_idx is not None:
            if self._sel_idx == idx:
                self._sel_idx = None
            elif self._sel_idx > idx:
                self._sel_idx -= 1
        self._rebuild_spline()
        self.update()
        if self._sel_idx is None:
            self.selectionCleared.emit()
        else:
            self._emit_selection()

    def set_selected_coord(self, axis: str, value: float):
        """Move the selected point's X or Y to `value` (normalized 0..1).

        Endpoints are edge-locked: editing one axis pins the other to its
        endpoint value (black -> 0, white -> 1), so the black point stays on
        x=0 or y=0 and the white point on x=1 or y=1. Interior points are free
        in Y and clamped in X between their neighbours."""
        i = self._sel_idx
        if i is None or not (0 <= i < len(self._pts)):
            return
        v = float(np.clip(value, 0.0, 1.0))
        n = len(self._pts)

        if i == 0:                                   # black endpoint
            if axis == "x":                          # slide bottom edge (y=0)
                nb = (self._pts[1][0] - 0.5) if n > 1 else self._SZ
                self._pts[0] = [float(np.clip(v * self._SZ, 0.0, max(0.0, nb))), self._SZ]
            else:                                    # slide left edge (x=0)
                self._pts[0] = [0.0, float(np.clip((1.0 - v) * self._SZ, 0.0, self._SZ))]
        elif i == n - 1:                             # white endpoint
            if axis == "x":                          # slide top edge (y=1)
                nb = (self._pts[-2][0] + 0.5) if n > 1 else 0.0
                self._pts[-1] = [float(np.clip(v * self._SZ, min(self._SZ, nb), self._SZ)), 0.0]
            else:                                    # slide right edge (x=1)
                self._pts[-1] = [self._SZ, float(np.clip((1.0 - v) * self._SZ, 0.0, self._SZ))]
        else:                                        # interior control
            sx, sy = self._pts[i]
            if axis == "x":
                xlo = self._pts[i - 1][0] + 0.5
                xhi = self._pts[i + 1][0] - 0.5
                sx = float(np.clip(v * self._SZ, xlo, xhi))
            else:
                sy = float(np.clip((1.0 - v) * self._SZ, 0.0, self._SZ))
            self._pts[i] = [sx, sy]

        self._rebuild_spline()
        self.update()
        self._emit_selection()

    # ── point initialisation ──────────────────────────────────

    def _init_default_points(self):
        self._pts = [
            [0.0,   self._SZ],   # black endpoint  (bottom-left)
            [self._SZ, 0.0],     # white endpoint  (top-right)
        ]
        self._rebuild_spline()
        self._clear_selection()

    # ── public API (matches old QGraphicsView version exactly) ─

    # --- scene / end-point introspection (used by dialog) ---

    @property
    def end_points(self):
        """Compat shim: return fake objects with .scenePos()."""
        class _FakePt:
            def __init__(self, x, y):
                self._x, self._y = x, y
            def scenePos(self):
                return QPointF(self._x, self._y)
        return [_FakePt(*self._pts[0]), _FakePt(*self._pts[-1])]

    @property
    def control_points(self):
        """
        Compat shim. Returns fake point objects whose .setPos(x, y) writes
        back into self._pts so GhsDialogPro can reposition handles in-place.
        """
        editor = self
        pts    = self._pts

        class _FakePt:
            def __init__(self, idx, x, y):
                self._idx = idx
                self._x, self._y = x, y
            def scenePos(self):
                return QPointF(self._x, self._y)
            def setPos(self, x, y):
                pts[self._idx][0] = float(x)
                pts[self._idx][1] = float(y)
                self._x, self._y  = float(x), float(y)
                editor._rebuild_spline()
                editor.update()

        return [_FakePt(i + 1, p[0], p[1]) for i, p in enumerate(self._pts[1:-1])]

    # --- callbacks ---

    def setPreviewCallback(self, callback):
        self.preview_callback = callback

    def setSymmetryCallback(self, fn):
        self.symmetry_callback = fn

    # --- curve access ---

    def getCurveFunction(self) -> PchipInterpolator | None:
        return self.curve_function

    def getCurvePoints(self) -> list[tuple[float, float]]:
        return list(self.curve_points)

    def get8bitLUT(self) -> np.ndarray:
        return self._make_lut(256).astype(np.uint8)

    def getLUT(self) -> np.ndarray:
        return (self._make_lut(65536) * 65535.0).clip(0, 65535).astype(np.uint16)

    def _make_lut(self, size: int) -> np.ndarray:
        pts = self.curve_points
        if not pts:
            return np.linspace(0, 1, size, dtype=np.float32)
        arr = np.array(pts, dtype=np.float64)
        xs  = arr[:, 0]
        ys  = self._SZ - arr[:, 1]          # flip Y → output goes up
        inp = np.linspace(0, self._SZ, size, dtype=np.float64)
        out = np.interp(inp, xs, ys)
        if size == 256:
            return np.clip(out / self._SZ * 255, 0, 255).astype(np.float32)
        return np.clip(out / self._SZ, 0.0, 1.0).astype(np.float32)

    # --- control handles (used by dialog for store/recall) ---

    def getControlHandles(self) -> list[tuple[float, float]]:
        return [(p[0], p[1]) for p in self._pts[1:-1]]

    def setControlHandles(self, handles: list[tuple[float, float]]):
        ep0 = self._pts[0]
        ep1 = self._pts[-1]
        self._pts = [ep0] + [[float(x), float(y)] for x, y in handles] + [ep1]
        self._clear_selection()
        self._rebuild_spline()
        self.update()

    # --- init / reset ---

    def initCurve(self):
        self._init_default_points()
        self._sym_x = None
        self._val_lines.clear()
        self.update()

    def updateCurve(self):
        self._rebuild_spline()
        self.update()

    # --- overlay curves ---

    def setOverlayCurves(self, overlays: dict[str, list[tuple[float, float]]], active_key: str):
        self._overlays = overlays
        self._overlay_active_key = active_key
        self.update()

    # --- value indicator lines ---

    def updateValueLines(self, r: float, g: float, b: float, grayscale: bool = False):
        if grayscale:
            self._val_lines = {"gray": r}
        else:
            self._val_lines = {"r": r, "g": g, "b": b}
        self.update()

    def clearValueLines(self):
        self._val_lines.clear()
        self.update()

    # --- symmetry / inflection ---

    def setSymmetryPoint(self, x: float, y: float):
        self._sym_x = float(x)
        self.update()

    def clearSymmetryLine(self):
        self._sym_x = None
        self.update()

    def redistributeHandlesByPivot(self, u: float):
        u = float(np.clip(u, 0.0, 1.0))
        controls = self._pts[1:-1]
        N = len(controls)
        if N == 0:
            return
        nL = N // 2
        nR = N - nL
        xL = np.linspace(0.0, u * self._SZ, nL + 2, dtype=np.float32)[1:-1]
        xR = np.linspace(u * self._SZ, self._SZ, nR + 2, dtype=np.float32)[1:-1]
        xs = np.concatenate([xL, xR]) if (nL and nR) else (xR if nL == 0 else xL)
        fn = self.curve_function
        ys = np.clip(fn(xs), 0.0, self._SZ) if callable(fn) else (self._SZ - xs)
        ep0 = self._pts[0]
        ep1 = self._pts[-1]
        self._pts = [ep0] + [[float(x), float(y)] for x, y in zip(xs, ys)] + [ep1]
        self._clear_selection()
        self._rebuild_spline()
        self.update()

    # --- black / white threshold readback (used by dialog) ---

    def current_black_white_thresholds(self) -> tuple[float | None, float | None]:
        bx = wx = None
        eps = 1.0
        p0, p1 = self._pts[0], self._pts[-1]
        for p in (p0, p1):
            x, y = p
            if abs(y - self._SZ) <= eps:   # bottom edge → black
                bx = float(np.clip(x / self._SZ, 0, 1))
            if abs(y - 0.0) <= eps:         # top edge → white
                wx = float(np.clip(x / self._SZ, 0, 1))
        return bx, wx

    # ── spline rebuild ───────────────────────────────────────

    def _rebuild_spline(self):
        pts = self._pts
        if len(pts) < 2:
            self.curve_function = None
            self.curve_points   = []
            return

        # sort by X, dedupe
        sorted_pts = sorted(pts, key=lambda p: p[0])
        xs, ys = [], []
        last_x = -1e9
        for p in sorted_pts:
            x = float(p[0])
            if x <= last_x:
                x = last_x + 1e-4
            xs.append(x); ys.append(float(p[1]))
            last_x = x

        try:
            interp = PchipInterpolator(xs, ys, extrapolate=True)
            self.curve_function = interp
            sx = np.linspace(xs[0], xs[-1], self._STEPS, dtype=np.float64)
            sy = np.clip(interp(sx), 0.0, self._SZ)
            self.curve_points = [(float(x), float(y)) for x, y in zip(sx, sy)]
        except Exception:
            self.curve_function = None
            self.curve_points   = list(zip(xs, ys))

        if self.preview_callback:
            lut = self.get8bitLUT()
            self.preview_callback(lut)

    # ── painting ─────────────────────────────────────────────

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        # Background
        p.fillRect(self.rect(), QColor(32, 32, 36))

        r = self._plot_rect()

        # Grid
        grid_pen = QPen(QColor(62, 62, 72), 1, Qt.PenStyle.DashLine)
        p.setPen(grid_pen)
        for i in range(11):
            t = i / 10.0
            px = r.left() + t * r.width()
            py = r.top()  + t * r.height()
            p.drawLine(QPointF(px, r.top()), QPointF(px, r.bottom()))
            p.drawLine(QPointF(r.left(), py), QPointF(r.right(), py))

        # Diagonal identity reference
        p.setPen(QPen(QColor(70, 70, 80), 1, Qt.PenStyle.DotLine))
        p.drawLine(self._to_px(0, self._SZ), self._to_px(self._SZ, 0))

        # Border
        p.setPen(QPen(QColor(75, 75, 85), 1))
        p.drawRect(r)

        # X-axis labels
        p.setFont(QFont("Segoe UI", 8))
        p.setPen(QColor(140, 140, 150))
        for i in range(11):
            val = i / 10.0
            sx  = val * self._SZ
            px  = self._to_px(sx, self._SZ)
            p.drawText(QRectF(px.x() - 16, r.bottom() + 3, 32, 14),
                       Qt.AlignmentFlag.AlignHCenter,
                       f"{val:.1f}")

        # Y-axis labels
        for i in range(11):
            val = i / 10.0
            sy  = (1.0 - val) * self._SZ   # scene Y (0=top=white)
            py  = self._to_px(0, sy)
            p.drawText(QRectF(0, py.y() - 7, r.left() - 3, 14),
                       Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                       f"{val:.1f}")

        # ── Overlay curves (inactive channels) ───────────────
        OV_COLORS = {
            "K":"#FFFFFF", "R":"#FF4A4A", "G":"#5CC45C", "B":"#4AA0FF",
            "L*":"#FFFFFF", "a*":"#FF8AB2", "b*":"#A6C8FF",
            "Chroma":"#FFD866", "Saturation":"#66FFD8",
        }
        for key, scene_pts in self._overlays.items():
            if key == self._overlay_active_key or len(scene_pts) < 2:
                continue
            pts_sorted = sorted(scene_pts, key=lambda t: t[0])
            ov_xs = np.array([t[0] for t in pts_sorted], dtype=np.float64)
            ov_ys = np.array([t[1] for t in pts_sorted], dtype=np.float64)
            if np.any(np.diff(ov_xs) <= 0):
                ov_xs += np.linspace(0, 1e-3, len(ov_xs))
            sx = np.linspace(ov_xs[0], ov_xs[-1], self._STEPS, dtype=np.float64)
            try:
                sy = PchipInterpolator(ov_xs, ov_ys, extrapolate=True)(sx)
            except Exception:
                sy = np.interp(sx, ov_xs, ov_ys)
            col = QColor(OV_COLORS.get(key, "#BBBBBB"))
            col.setAlpha(80)
            pen = QPen(col, 1)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            path = QPainterPath()
            first = True
            for x, y in zip(sx, sy):
                pt = self._to_px(float(x), float(np.clip(y, 0, self._SZ)))
                if first:
                    path.moveTo(pt); first = False
                else:
                    path.lineTo(pt)
            p.drawPath(path)

        # ── Symmetry / inflection line ───────────────────────
        if self._sym_x is not None:
            sym_pen = QPen(QColor(255, 220, 60), 1, Qt.PenStyle.DashLine)
            p.setPen(sym_pen)
            top = self._to_px(self._sym_x, 0)
            bot = self._to_px(self._sym_x, self._SZ)
            p.drawLine(top, bot)

        # ── Value-indicator lines ─────────────────────────────
        LINE_COLORS = {
            "r": QColor(255, 70, 70),
            "g": QColor(70, 220, 70),
            "b": QColor(70, 130, 255),
            "gray": QColor(180, 180, 180),
        }
        for key, val in self._val_lines.items():
            if val is None:
                continue
            col = LINE_COLORS.get(key, QColor(200, 200, 200))
            col.setAlpha(200)
            p.setPen(QPen(col, 1))
            sx = float(val) * self._SZ
            top = self._to_px(sx, 0)
            bot = self._to_px(sx, self._SZ)
            p.drawLine(top, bot)

        # ── Active curve ──────────────────────────────────────
        if len(self.curve_points) >= 2:
            # Shadow
            sh_pen = QPen(QColor(0, 0, 0, 160), 5)
            sh_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            sh_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            path = QPainterPath()
            first = True
            for sx, sy in self.curve_points:
                pt = self._to_px(sx, float(np.clip(sy, 0, self._SZ)))
                if first:
                    path.moveTo(pt); first = False
                else:
                    path.lineTo(pt)
            p.setPen(sh_pen)
            p.drawPath(path)
            # Foreground
            fg_pen = QPen(QColor(255, 255, 255), 2)
            fg_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            fg_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            p.setPen(fg_pen)
            p.drawPath(path)

        # ── Control points ────────────────────────────────────
        for i, (sx, sy) in enumerate(self._pts):
            is_endpoint = (i == 0 or i == len(self._pts) - 1)
            is_hover    = (i == self._hover_idx)
            is_drag     = (i == self._drag_idx)

            pt = self._to_px(sx, sy)

            if is_drag:
                outer_c, inner_c, ro, ri = QColor(255,255,80),  QColor(255,200,0),   9, 5
            elif is_hover:
                outer_c, inner_c, ro, ri = QColor(200,200,255), QColor(160,160,255), 8, 4
            elif is_endpoint:
                outer_c, inner_c, ro, ri = QColor(255,120,80),  QColor(220,80,40),   7, 3
            else:
                outer_c, inner_c, ro, ri = QColor(140,230,140), QColor(80,200,80),   7, 3

            p.setPen(QPen(outer_c, 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(pt, ro, ro)
            p.setBrush(QBrush(inner_c))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(pt, ri, ri)

            if is_drag or is_hover:
                x_norm = sx / self._SZ
                y_norm = 1.0 - sy / self._SZ
                lbl = self.tr("in {0:.3f}  out {1:.3f}").format(x_norm, y_norm)
                p.setFont(QFont("Segoe UI", 8))
                p.setPen(QColor(255, 240, 180))
                tx = min(pt.x() + 12, self.width() - 110)
                ty = max(pt.y() - 14, 4)
                p.drawText(QRectF(tx, ty, 105, 14), Qt.AlignmentFlag.AlignLeft, lbl)

        p.end()

    # ── mouse events ─────────────────────────────────────────

    def mousePressEvent(self, event):
        pos = QPointF(event.position())

        # Ctrl+left → inflection/symmetry pick
        if (event.button() == Qt.MouseButton.LeftButton
                and event.modifiers() & Qt.KeyboardModifier.ControlModifier):
            sx, _ = self._from_px(pos)
            self._sym_x = sx
            u = sx / self._SZ
            self.update()
            if self.symmetry_callback:
                self.symmetry_callback(u, 1.0 - u)
            return

        if event.button() == Qt.MouseButton.LeftButton:
            idx = self._hit_test(pos, cycle=True)
            if idx is not None:
                self._drag_idx = idx
                self._sel_idx  = idx
                self._emit_selection()
            else:
                sx, sy = self._from_px(pos)
                r = self._plot_rect()
                # only add a point if click is inside the plot area
                if r.contains(pos):
                    self._insert_control(sx, sy)
            self.update()

        elif event.button() == Qt.MouseButton.RightButton:
            idx = self._hit_test(pos)
            if idx is not None:
                self._delete_interior(idx)

    def mouseMoveEvent(self, event):
        pos = QPointF(event.position())

        if self._drag_idx is not None:
            idx = self._drag_idx
            sx, sy = self._from_px(pos)

            if idx == 0:
                # black endpoint: slides along bottom or left edges
                self._move_black_endpoint(sx, sy, pos)
            elif idx == len(self._pts) - 1:
                # white endpoint: slides along top or right edges
                self._move_white_endpoint(sx, sy, pos)
            else:
                # interior control: free within X neighbours
                xlo = self._pts[idx - 1][0] + 0.5
                xhi = self._pts[idx + 1][0] - 0.5
                self._pts[idx][0] = float(np.clip(sx, xlo, xhi))
                self._pts[idx][1] = float(np.clip(sy, 0, self._SZ))

            self._rebuild_spline()
            self.update()
            self._sel_idx = self._drag_idx
            self._emit_selection()
        else:
            new_hover = self._hit_test(pos)
            if new_hover != self._hover_idx:
                self._hover_idx = new_hover
                self.update()
            r = self._plot_rect()
            if new_hover is not None:
                self.setCursor(Qt.CursorShape.SizeAllCursor)
            elif r.contains(pos):
                self.setCursor(Qt.CursorShape.CrossCursor)
            else:
                self.unsetCursor()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_idx = None
            self.update()

    def mouseDoubleClickEvent(self, event):
        pos = QPointF(event.position())
        idx = self._hit_test(pos)
        if idx is not None:
            self._delete_interior(idx)
        elif idx is None:
            # double-click on empty space → add point (same as single click,
            # but single already added it; this just prevents a ghost second add)
            pass

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Delete:
            # delete hovered (else selected) interior point
            tgt = self._hover_idx if self._hover_idx is not None else self._sel_idx
            if tgt is not None:
                self._delete_interior(tgt)
        super().keyPressEvent(event)

    # ── endpoint constrained movement ────────────────────────

    def _move_black_endpoint(self, sx: float, sy: float, pos: QPointF):
        """Black point slides on bottom edge (y=360) or left edge (x=0)."""
        r   = self._plot_rect()
        # which edge is pos closer to?
        d_bottom = abs(pos.y() - r.bottom())
        d_left   = abs(pos.x() - r.left())
        right_neighbor_x = self._pts[1][0] if len(self._pts) > 1 else self._SZ
        if d_left <= d_bottom:
            self._pts[0] = [0.0, float(np.clip(sy, 0, self._SZ))]
        else:
            self._pts[0] = [float(np.clip(sx, 0, right_neighbor_x - 0.5)), self._SZ]

    def _move_white_endpoint(self, sx: float, sy: float, pos: QPointF):
        """White point slides on top edge (y=0) or right edge (x=360)."""
        r   = self._plot_rect()
        d_top   = abs(pos.y() - r.top())
        d_right = abs(pos.x() - r.right())
        left_neighbor_x = self._pts[-2][0] if len(self._pts) > 1 else 0.0
        if d_right <= d_top:
            self._pts[-1] = [self._SZ, float(np.clip(sy, 0, self._SZ))]
        else:
            self._pts[-1] = [float(np.clip(sx, left_neighbor_x + 0.5, self._SZ)), 0.0]

    # ── insert control point ──────────────────────────────────

    def _insert_control(self, sx: float, sy: float, start_drag: bool = True):
        # find insertion index (keep X-sorted)
        ins = 1
        for i, (px, _) in enumerate(self._pts[1:-1], start=1):
            if px < sx:
                ins = i + 1
        self._pts.insert(ins, [sx, sy])
        if start_drag:
            self._drag_idx = ins
            self._sel_idx  = ins
        elif self._sel_idx is not None and self._sel_idx >= ins:
            self._sel_idx += 1
        self._rebuild_spline()
        if start_drag:
            self._emit_selection()

    # ── compatibility shims (no-ops or delegating) ────────────

    def addControlPoint(self, x: float, y: float, lock_axis=None):
        """
        Add a single interior control point.

        GHS pre-population pattern: it calls addControlPoint(0, 0) N times
        when control_points is empty, then immediately overwrites positions
        via setPos(). To avoid stacking N points at x=0 (which collides with
        the black endpoint), we spread them evenly across the input range on
        the identity line when x==0 and y==0.
        """
        sx, sy = float(x), float(y)
        if sx == 0.0 and sy == 0.0:
            # GHS sentinel: insert a placeholder evenly spaced on identity line
            n_existing = len(self._pts) - 2  # current interior count
            # place at equally-spaced x, on the identity diagonal (y = SZ - x)
            frac = (n_existing + 1) / 21.0   # 20 points → fracs 1/21..20/21
            frac = float(np.clip(frac, 0.01, 0.99))
            sx = frac * self._SZ
            sy = self._SZ - sx               # identity: output == input
        self._insert_control(sx, sy, start_drag=False)
        self.update()

    def addEndPoint(self, *args, **kwargs):
        pass  # endpoints are always at index 0 and -1

    # curve_item is referenced by GhsDialogPro._recolor_curve(); return a
    # no-op shim so it doesn't crash (colour is ignored on native-paint canvas).
    @property
    def curve_item(self):
        class _NullItem:
            def setPen(self, *a, **kw): pass
            def isValid(self): return False
            def __bool__(self): return False
        return _NullItem()


# ── ImageLabel (unchanged) ────────────────────────────────────────────────────

class ImageLabel(QLabel):
    mouseMoved = pyqtSignal(float, float)
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
    def mouseMoveEvent(self, event):
        self.mouseMoved.emit(event.position().x(), event.position().y())
        super().mouseMoveEvent(event)

# ─────────────────────────────────────────────────────────────
# Histogram + transfer-curve view
#
# Shared by CurvesDialogPro and GhsDialogPro. Draws per-channel histograms
# with x-zoom/pan and, optionally, the exact transfer curve that will be
# applied — no spline, no resampled control points, so the drawing cannot
# drift from the result.
#
# Two ways to feed it the "after" state:
#   set_result(lut=...)          - push the before-histogram through a
#                                  monotone LUT (cheap; GHS uses this)
#   set_result(result_image=...) - histogram an already-processed image
#                                  (Curves uses this, because it composites
#                                  several LUTs plus Lab/HSV round-trips and
#                                  there is no single LUT to push through)
# ─────────────────────────────────────────────────────────────

_HIST_BINS          = 8192      # useful when zoomed into the first 1-2%
_CURVE_POINTS       = 1024
_SMOOTH_PX          = 2.5       # Gaussian kernel width in SCREEN pixels
_HIST_SAMPLES_REF   = 2_000_000 # reference pass: once per image load
_HIST_SAMPLES_LIVE  = 600_000   # live pass: every debounce tick

_HV_CH_COLORS = {
    "K": QColor(220, 220, 220),
    "R": QColor(255,  80,  80),
    "G": QColor(110, 220,  95),
    "B": QColor( 80, 145, 255),
}
_HV_MARKER_COLORS = {
    "SP": QColor(255, 255, 255),
    "LP": QColor( 90, 135, 255),
    "HP": QColor(255, 210,  80),
    "BP": QColor(255, 120, 120),
}

# "b*" must not resolve to the blue channel, and Chroma/Saturation/L*/a*
# have no channel of their own — they all fall back to K.
_HV_CHANNEL_ALIASES = {
    "K": "K", "K (BRIGHTNESS)": "K", "BRIGHTNESS": "K", "LUMA": "K",
    "R": "R", "RED": "R",
    "G": "G", "GREEN": "G",
    "B": "B", "BLUE": "B",
}


def _hist_of(a, max_n=_HIST_SAMPLES_REF):
    flat = np.asarray(a, dtype=np.float32).ravel()
    if flat.size > max_n:
        flat = flat[:: max(1, flat.size // max_n)]
    flat = flat[np.isfinite(flat)]
    if flat.size == 0:
        flat = np.zeros(1, dtype=np.float32)
    h, _ = np.histogram(np.clip(flat, 0.0, 1.0), bins=_HIST_BINS, range=(0.0, 1.0))
    return h.astype(np.float32)


def _channel_hists(img, max_n=_HIST_SAMPLES_REF):
    arr = np.asarray(img, dtype=np.float32)
    out = {}
    if arr.ndim == 3 and arr.shape[2] >= 3:
        for i, name in enumerate(("R", "G", "B")):
            out[name] = _hist_of(arr[..., i], max_n)
        out["K"] = (out["R"] + out["G"] + out["B"]) / 3.0
        return True, out
    h = _hist_of(arr if arr.ndim == 2 else arr[..., 0], max_n)
    for name in ("K", "R", "G", "B"):
        out[name] = h
    return False, out


def _remap_hist(hist, lut):
    """
    Push a histogram through a monotone LUT, treating each bin as an INTERVAL
    rather than a point.

    Mapping bin centres and bincount-ing leaves gaps wherever the transform
    expands the input — adjacent centres land 2-3 output bins apart and
    everything between gets nothing, which reads as a comb. Since the LUT is
    monotone the correct answer is the input CDF resampled onto the output
    axis: exact, mass-preserving, no gaps, and it degrades gracefully where
    the LUT is flat because the image is clipping.
    """
    n = int(hist.size)
    edges = np.linspace(0.0, 1.0, n + 1)
    idx = np.clip((edges * (lut.size - 1)).astype(np.int64), 0, lut.size - 1)
    edges_out = np.asarray(lut, dtype=np.float64)[idx]
    cdf = np.concatenate(([0.0], np.cumsum(hist, dtype=np.float64)))
    out = np.diff(np.interp(edges, edges_out, cdf))
    return np.maximum(out, 0.0).astype(np.float32)


def _clip_pct(hist, lut):
    centers = (np.arange(_HIST_BINS, dtype=np.float64) + 0.5) / _HIST_BINS
    idx = np.clip((centers * (lut.size - 1)).astype(np.int64), 0, lut.size - 1)
    mapped = np.asarray(lut, dtype=np.float64)[idx]
    total = float(hist.sum())
    if total <= 0.0:
        return 0.0, 0.0
    return (float(hist[mapped <= 0.0].sum()) / total * 100.0,
            float(hist[mapped >= 1.0].sum()) / total * 100.0)


def _smooth_path(pts):
    """
    Quadratic Beziers through segment midpoints: every sample becomes a control
    point and the result is C1 continuous, so the outline reads as a curve
    instead of a polyline.
    """
    path = QPainterPath()
    if not pts:
        return path
    path.moveTo(pts[0][0], pts[0][1])
    if len(pts) < 3:
        for x, y in pts[1:]:
            path.lineTo(x, y)
        return path
    for i in range(1, len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        path.quadTo(x0, y0, (x0 + x1) * 0.5, (y0 + y1) * 0.5)
    path.lineTo(pts[-1][0], pts[-1][1])
    return path


class _HistCanvas(QWidget):
    pivotPicked  = pyqtSignal(float)
    rangeChanged = pyqtSignal(float, float)

    def __init__(self, parent=None, min_h=190):
        super().__init__(parent)
        self.setMinimumSize(240, int(min_h))
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._is_rgb = False
        self._channel = "K"
        self._before = {}
        self._after = {}
        self._curve = None
        self._markers = {}
        self._log = False
        self._x0, self._x1 = 0.0, 1.0
        self._vlines = None

    # -- data
    def set_histograms(self, is_rgb, before, after):
        self._is_rgb, self._before, self._after = bool(is_rgb), before or {}, after or {}
        self.update()

    def set_curve(self, c):
        self._curve = c; self.update()

    def set_markers(self, m):
        self._markers = dict(m or {}); self.update()

    def set_channel(self, ch):
        self._channel = ch if ch in _HV_CH_COLORS else "K"; self.update()

    def set_log(self, on):
        self._log = bool(on); self.update()

    def set_value_lines(self, r, g, b, gray):
        self._vlines = (r, g, b, bool(gray)); self.update()

    def clear_value_lines(self):
        self._vlines = None; self.update()

    # -- x range
    def view_range(self):
        return self._x0, self._x1

    def set_view_range(self, x0, x1, emit=True):
        x0 = float(np.clip(x0, 0.0, 1.0)); x1 = float(np.clip(x1, 0.0, 1.0))
        if x1 <= x0:
            x0, x1 = 0.0, 1.0
        self._x0, self._x1 = x0, x1
        self.update()
        if emit:
            self.rangeChanged.emit(x0, x1)

    def reset_view(self):
        self.set_view_range(0.0, 1.0)

    def zoom_x(self, factor, center=0.5):
        span = max(1e-6, self._x1 - self._x0)
        new = float(np.clip(span * factor, 0.0005, 1.0))
        if new >= 0.999999:
            self.reset_view(); return
        c = float(np.clip(center, 0.0, 1.0))
        x0 = self._x0 + c * span - new * c
        x1 = x0 + new
        if x0 < 0.0: x1 -= x0; x0 = 0.0
        if x1 > 1.0: x0 -= (x1 - 1.0); x1 = 1.0
        self.set_view_range(max(0.0, x0), min(1.0, x1))

    def pan_to_fraction(self, f):
        span = max(1e-9, self._x1 - self._x0)
        if span >= 0.999999:
            self.reset_view(); return
        x0 = float(np.clip(f, 0.0, 1.0)) * (1.0 - span)
        self.set_view_range(x0, x0 + span)

    # -- geometry
    def _plot_rect(self):
        return self.rect().adjusted(8, 6, -8, -6)

    def _px(self, v, rect):
        span = max(1e-9, self._x1 - self._x0)
        return rect.left() + rect.width() * (float(v) - self._x0) / span

    def _vis(self, v):
        return self._x0 <= float(v) <= self._x1

    def _names(self):
        if self._channel == "K":
            return ("R", "G", "B") if self._is_rgb else ("K",)
        return (self._channel,)

    # -- events
    def _emit_pivot(self, ev):
        rect = self._plot_rect(); p = ev.position()
        if not rect.contains(int(p.x()), int(p.y())):
            return False
        nx = (float(p.x()) - rect.left()) / max(1.0, float(rect.width() - 1))
        self.pivotPicked.emit(float(np.clip(self._x0 + nx * (self._x1 - self._x0), 0.0, 1.0)))
        ev.accept()
        return True

    def mouseDoubleClickEvent(self, ev):
        if not self._emit_pivot(ev):
            super().mouseDoubleClickEvent(ev)

    def mousePressEvent(self, ev):
        if (ev.modifiers() & Qt.KeyboardModifier.ControlModifier) and self._emit_pivot(ev):
            return
        super().mousePressEvent(ev)

    def wheelEvent(self, ev):
        rect = self._plot_rect(); p = ev.position()
        if rect.contains(int(p.x()), int(p.y())):
            nx = (float(p.x()) - rect.left()) / max(1.0, float(rect.width() - 1))
            d = ev.angleDelta().y()
            if d > 0:   self.zoom_x(0.80, nx)
            elif d < 0: self.zoom_x(1.25, nx)
            ev.accept(); return
        super().wheelEvent(ev)

    # -- painting
    def _draw_hists(self, p, rect, coll, fill_a, line_a):
        w = max(1, rect.width())
        n = _HIST_BINS

        i0 = int(np.floor(self._x0 * (n - 1)))
        i1 = int(np.ceil(self._x1 * (n - 1)))
        i0 = max(0, min(n - 2, i0))
        i1 = max(i0 + 1, min(n - 1, i1))
        n_vis = i1 - i0 + 1

        # Kernel in screen pixels, so it tracks the zoom: wide in bins when
        # zoomed out (anti-aliases bins sharing a pixel), narrow when zoomed in
        # (keeps real structure). The Bezier outline covers the rest.
        sigma = max(0.6, _SMOOTH_PX * n_vis / float(w))
        rad = int(min(128, max(1, round(3.0 * sigma))))
        kern = np.exp(-0.5 * (np.arange(-rad, rad + 1) / sigma) ** 2)
        kern /= kern.sum()

        lo = max(0, i0 - rad)
        hi = min(n - 1, i1 + rad)
        src_x = np.arange(lo, hi + 1, dtype=np.float64)

        m_out = int(max(2, min(n_vis, 2 * w)))
        pos = np.linspace(float(i0), float(i1), m_out)

        for name in self._names():
            h = coll.get(name)
            if h is None or h.size != n:
                continue

            seg = np.asarray(h[lo:hi + 1], dtype=np.float64)
            if self._log:
                seg = np.log10(seg + 1.0)
            seg = np.convolve(np.pad(seg, rad, mode="edge"), kern, mode="valid")

            vals = np.interp(pos, src_x, seg)
            mx = float(vals.max())
            if mx <= 0.0:
                continue
            vals = vals / mx

            bottom = float(rect.bottom())
            pts = []
            for xb, v in zip(pos, vals):
                x = self._px(xb / (n - 1), rect)
                y = bottom - rect.height() * float(v)
                pts.append((float(x), float(y)))

            outline = _smooth_path(pts)
            filled = QPainterPath(outline)
            filled.lineTo(pts[-1][0], bottom)
            filled.lineTo(pts[0][0], bottom)
            filled.closeSubpath()

            col = QColor(_HV_CH_COLORS[name])
            f = QColor(col); f.setAlpha(fill_a)
            l = QColor(col); l.setAlpha(line_a)
            p.fillPath(filled, f)
            p.setPen(QPen(l, 1))
            p.drawPath(outline)

    def _draw_curve(self, p, rect):
        p.setPen(QPen(QColor(120, 120, 120, 110), 1, Qt.PenStyle.DashLine))
        p.drawLine(rect.left(),  int(rect.bottom() - rect.height() * self._x0),
                   rect.right(), int(rect.bottom() - rect.height() * self._x1))
        if self._curve is None:
            return
        c = np.asarray(self._curve, dtype=np.float32)
        if c.size < 2:
            return
        # sample the VISIBLE range, otherwise a zoomed view keeps only a
        # handful of samples and the curve vanishes at the zoom floor
        m = int(max(2, min(2 * max(1, rect.width()), _CURVE_POINTS)))
        xs = np.linspace(self._x0, self._x1, m)
        idx = np.clip((xs * (c.size - 1)).astype(np.int64), 0, c.size - 1)
        ys = np.clip(c[idx], 0.0, 1.0)

        bottom = float(rect.bottom()); h = rect.height()
        path = QPainterPath()
        path.moveTo(float(self._px(xs[0], rect)), float(bottom - h * float(ys[0])))
        for i in range(1, m):
            path.lineTo(float(self._px(xs[i], rect)), float(bottom - h * float(ys[i])))
        col = QColor(_HV_CH_COLORS[self._channel]); col.setAlpha(235)
        p.setPen(QPen(col, 2)); p.drawPath(path)

    def _draw_markers(self, p, rect):
        for name, val in self._markers.items():
            if val is None or not self._vis(val):
                continue
            col = _HV_MARKER_COLORS.get(name, QColor(200, 200, 200))
            x = self._px(float(np.clip(val, 0.0, 1.0)), rect)
            p.setPen(QPen(col, 1, Qt.PenStyle.DashLine))
            p.drawLine(int(x), rect.top(), int(x), rect.bottom())
            p.setPen(col); p.drawText(int(x) + 3, rect.top() + 12, name)

    def _draw_vlines(self, p, rect):
        if self._vlines is None:
            return
        r, g, b, gray = self._vlines
        items = [(r, _HV_CH_COLORS["K"])] if gray else [
            (r, _HV_CH_COLORS["R"]), (g, _HV_CH_COLORS["G"]), (b, _HV_CH_COLORS["B"])]
        for val, col in items:
            if not self._vis(val):
                continue
            c = QColor(col); c.setAlpha(170)
            x = self._px(float(np.clip(val, 0.0, 1.0)), rect)
            p.setPen(QPen(c, 1, Qt.PenStyle.DotLine))
            p.drawLine(int(x), rect.top(), int(x), rect.bottom())

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = self._plot_rect()
        p.fillRect(self.rect(), QColor(7, 7, 7))
        p.fillRect(rect, QColor(0, 0, 0))

        major = QPen(QColor(65, 65, 65), 1, Qt.PenStyle.SolidLine)
        minor = QPen(QColor(42, 42, 42), 1, Qt.PenStyle.DotLine)
        for i in range(11):
            x = rect.left() + rect.width() * i / 10.0
            y = rect.top() + rect.height() * i / 10.0
            p.setPen(major if i in (0, 5, 10) else minor)
            p.drawLine(int(x), rect.top(), int(x), rect.bottom())
            p.drawLine(rect.left(), int(y), rect.right(), int(y))

        self._draw_hists(p, rect, self._before, 18, 90)
        self._draw_hists(p, rect, self._after,  55, 175)
        self._draw_curve(p, rect)
        self._draw_markers(p, rect)
        self._draw_vlines(p, rect)

        if self._x0 > 0.0 or self._x1 < 1.0:
            p.setPen(QColor(190, 190, 190, 190))
            p.drawText(rect.left() + 6, rect.bottom() - 5,
                       f"x: {self._x0:.5f} \u2013 {self._x1:.5f}")
        p.setPen(QPen(QColor(115, 115, 115), 1))
        p.drawRect(rect)
        p.end()


class StretchCurveView(QWidget):
    """
    Histogram + optional transfer curve.

    compact=True  drops the clip readout — use it where the host dialog
                  already reports clipping (CurvesDialogPro does, per channel
                  with counts, in its status line).
    show_curve=False draws histograms only.

    Also exposes a small CurveEditor-shaped facade (setSymmetryPoint /
    clearSymmetryLine / updateValueLines / control_points / curve_item / ...)
    so GhsDialogPro can use it in place of the editor unchanged.
    """

    pivotPicked = pyqtSignal(float)

    control_points = ()
    curve_item = None

    def __init__(self, parent=None, compact=False, show_curve=True, min_canvas_h=None):
        super().__init__(parent)
        self._sym_cb = None
        self._preview_cb = None
        self._is_rgb = False
        self._before = {}
        self._after_direct = None
        self._lut = None
        self._channel = "K"
        self._compact = bool(compact)
        self._show_curve = bool(show_curve)

        if min_canvas_h is None:
            min_canvas_h = 120 if compact else 190
        self.canvas = _HistCanvas(self, min_h=min_canvas_h)

        self.chk_log  = QCheckBox(self.tr("Log"))
        self.chk_log.setToolTip(self.tr(
            "Draws the histogram height on a log scale so small peaks and faint tails are visible. "
            "Display only; the image is not changed."))
        self.btn_zout = QPushButton("-");   self.btn_zout.setFixedWidth(24)
        self.btn_zin  = QPushButton("+");   self.btn_zin.setFixedWidth(24)
        self.btn_1to1 = QPushButton("1:1"); self.btn_1to1.setFixedWidth(38)
        self.btn_zout.setToolTip(self.tr("Zoom out (x axis)"))
        self.btn_zin.setToolTip(self.tr("Zoom in (x axis)"))
        self.btn_1to1.setToolTip(self.tr("Reset x axis to full range"))
        if compact:
            for _w in (self.btn_zout, self.btn_zin, self.btn_1to1):
                _w.setMaximumHeight(20)

        head = QHBoxLayout(); head.setContentsMargins(0, 0, 0, 0); head.setSpacing(4)
        head.addWidget(self.chk_log); head.addStretch(1)
        head.addWidget(self.btn_zout); head.addWidget(self.btn_zin); head.addWidget(self.btn_1to1)

        self.pan = QScrollBar(Qt.Orientation.Horizontal)
        self.pan.setRange(0, 10000); self.pan.setPageStep(10000)
        self.pan.setSingleStep(100); self.pan.setEnabled(False)
        self.pan.setToolTip(self.tr("Pan the visible histogram range after zooming"))
        if compact:
            self.pan.setFixedHeight(12)

        self.lbl_clip = QLabel(self.tr("Clip %: {0:.4f} shadows / {1:.4f} highlights").format(0.0, 0.0))
        self.lbl_clip.setStyleSheet("color: #9a9a9a; font-size: 11px;")
        self.lbl_clip.setVisible(not compact)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(2)
        lay.addLayout(head)
        lay.addWidget(self.canvas, 1)
        lay.addWidget(self.pan)
        if not compact:
            lay.addWidget(self.lbl_clip)

        self._pan_syncing = False
        self.chk_log.toggled.connect(self.canvas.set_log)
        self.btn_zin.clicked.connect(lambda: self.canvas.zoom_x(0.80, 0.5))
        self.btn_zout.clicked.connect(lambda: self.canvas.zoom_x(1.25, 0.5))
        self.btn_1to1.clicked.connect(self.canvas.reset_view)
        self.canvas.rangeChanged.connect(self._sync_pan)
        self.pan.valueChanged.connect(self._on_pan)
        self.canvas.pivotPicked.connect(self._on_pivot)

    def sizeHint(self):
        return QSize(340, 160 if self._compact else 300)

    def _sync_pan(self, x0, x1):
        span = max(0.0, float(x1) - float(x0))
        self._pan_syncing = True
        try:
            if span >= 0.999999:
                self.pan.setEnabled(False); self.pan.setPageStep(10000); self.pan.setValue(0)
            else:
                self.pan.setEnabled(True)
                self.pan.setPageStep(max(1, int(round(span * 10000))))
                self.pan.setValue(int(np.clip(round(x0 / max(1e-9, 1.0 - span) * 10000), 0, 10000)))
        finally:
            self._pan_syncing = False

    def _on_pan(self, v):
        if not self._pan_syncing:
            self.canvas.pan_to_fraction(v / 10000.0)

    def _on_pivot(self, u):
        self.pivotPicked.emit(float(u))
        if callable(self._sym_cb):
            try:
                self._sym_cb(float(u), 0.0)
            except Exception:
                pass

    # -- primary API
    def set_reference_image(self, img):
        """The unmodified image. Call once whenever the document changes."""
        if img is None:
            self._is_rgb, self._before = False, {}
        else:
            self._is_rgb, self._before = _channel_hists(img, _HIST_SAMPLES_REF)
        self._refresh()

    def set_result(self, result_image=None, lut=None, markers=None, clear_result=False):
        """
        Update the 'after' state in one call, so a caller that has both a LUT
        and a processed image doesn't trigger two repaints per tick.

        result_image wins over lut for the histogram; lut still drives the
        transfer curve and the clip readout.
        """
        if result_image is not None:
            _rgb, self._after_direct = _channel_hists(result_image, _HIST_SAMPLES_LIVE)
        elif clear_result:
            self._after_direct = None
        if lut is not None:
            self._lut = np.asarray(lut, dtype=np.float32)
        elif clear_result:
            self._lut = None
        if markers is not None:
            self.canvas.set_markers(markers)
        self._refresh()

    def set_lut(self, lut01, markers=None):
        """LUT-only path (GHS)."""
        self._lut = None if lut01 is None else np.asarray(lut01, dtype=np.float32)
        self._after_direct = None
        if markers is not None:
            self.canvas.set_markers(markers)
        self._refresh()

    def set_markers(self, m):
        self.canvas.set_markers(m)

    def set_curve_visible(self, on: bool):
        self._show_curve = bool(on)
        self._refresh()

    def set_channel(self, ch):
        """Accepts 'K', 'K (Brightness)', 'R', 'G', 'B'. Anything else -> K."""
        self._channel = _HV_CHANNEL_ALIASES.get(str(ch or "K").strip().upper(), "K")
        self.canvas.set_channel(self._channel)
        self._refresh()

    def _refresh(self):
        if not self._before:
            self.canvas.set_histograms(self._is_rgb, {}, {})
            self.canvas.set_curve(None)
            return

        self.canvas.set_curve(self._lut if (self._show_curve and self._lut is not None) else None)

        if self._after_direct is not None:
            after = dict(self._after_direct)
        elif self._lut is not None:
            touched = ("R", "G", "B") if self._channel == "K" else (self._channel,)
            after = {}
            for name in ("R", "G", "B", "K"):
                h = self._before.get(name)
                if h is None:
                    continue
                after[name] = _remap_hist(h, self._lut) if (name in touched or name == "K") else h
        else:
            after = {}

        self.canvas.set_histograms(self._is_rgb, self._before, after)

        if not self._compact and self._lut is not None:
            ref = self._before.get("K", self._before.get("R"))
            if ref is not None:
                lo, hi = _clip_pct(ref, self._lut)
                self.lbl_clip.setText(self.tr("Clip %: {0:.4f} shadows / {1:.4f} highlights").format(lo, hi))

    # -- CurveEditor compatibility facade
    def setPreviewCallback(self, cb):   self._preview_cb = cb
    def setSymmetryCallback(self, cb):  self._sym_cb = cb
    def initCurve(self):                pass
    def updateCurve(self):              pass
    def addControlPoint(self, *a, **k): pass
    def getCurveFunction(self):         return None

    def setSymmetryPoint(self, x360, _y=0.0):
        m = dict(self.canvas._markers)
        m["SP"] = float(np.clip(float(x360) / 360.0, 0.0, 1.0))
        self.canvas.set_markers(m)

    def clearSymmetryLine(self):
        m = dict(self.canvas._markers); m.pop("SP", None)
        self.canvas.set_markers(m)

    def updateValueLines(self, r, g, b, grayscale=False):
        self.canvas.set_value_lines(r, g, b, grayscale)

    def clearValueLines(self):
        self.canvas.clear_value_lines()

# ── misc helpers (unchanged from original) ────────────────────────────────────

def _downsample_for_preview(img01: np.ndarray, max_w: int = 1200) -> np.ndarray:
    h, w = img01.shape[:2]
    if w <= max_w:
        return img01.copy()
    s = max_w / float(w)
    new_w, new_h = max_w, int(round(h * s))
    # Resize the float data. This used to go through 8-bit first, which left a
    # linear frame (median ~0.001) with ~100 levels and half its pixels at 0.0,
    # so Curves / GHS previewed posterized bands that Apply (float) never makes.
    src = np.ascontiguousarray(np.clip(img01, 0, 1), dtype=np.float32)
    try:
        import cv2
        out = cv2.resize(src, (new_w, new_h), interpolation=cv2.INTER_AREA)
    except Exception:
        y_idx = np.linspace(0, h-1, new_h).astype(np.int32)
        x_idx = np.linspace(0, w-1, new_w).astype(np.int32)
        out = src[y_idx][:, x_idx]
    return out.astype(np.float32, copy=False)


def build_curve_lut(curve_func, size=65536):
    x = np.linspace(0.0, 360.0, size, dtype=np.float32)
    y = 360.0 - curve_func(x)
    return (y / 360.0).clip(0.0, 1.0).astype(np.float32)


def _apply_lut_float01_channel(ch, lut01):
    idx = np.clip((ch * (len(lut01)-1)).astype(np.int32), 0, len(lut01)-1)
    return lut01[idx]

def _apply_lut_rgb(img01, lut01):
    try:
        return _nb_apply_lut_color(img01.astype(np.float32, copy=False), lut01.astype(np.float32, copy=False))
    except Exception:
        idx = np.clip((img01 * (len(lut01)-1)).astype(np.int32), 0, len(lut01)-1)
        return lut01[idx]

def _np_apply_lut_channel(ch, lut01):
    idx = np.clip((ch * (len(lut01)-1)).astype(np.int32), 0, len(lut01)-1)
    return lut01[idx]

def _np_apply_lut_rgb(img01, lut01):
    idx = np.clip((img01 * (len(lut01)-1)).astype(np.int32), 0, len(lut01)-1)
    return lut01[idx]

# color-space fallbacks (vectorized NumPy) — identical to original
_M_rgb2xyz = np.array([[0.4124564, 0.3575761, 0.1804375],
                       [0.2126729, 0.7151522, 0.0721750],
                       [0.0193339, 0.1191920, 0.9503041]], dtype=np.float32)
_M_xyz2rgb = np.array([[ 3.2404542,-1.5371385,-0.4985314],
                       [-0.9692660, 1.8760108, 0.0415560],
                       [ 0.0556434,-0.2040259, 1.0572252]], dtype=np.float32)
_Xn, _Yn, _Zn = 0.95047, 1.00000, 1.08883
_delta  = 6.0/29.0
_delta3 = _delta**3
_kappa  = 24389.0/27.0
_eps    = 216.0/24389.0

def _np_rgb_to_xyz(rgb01):
    # Explicit element-wise formulation instead of `@` / BLAS matmul.
    # BLAS matmul is NOT reliably thread-safe on Windows with the MKL
    # backends numpy ships with — concurrent calls from the main thread
    # (preview / histogram) and the background worker (full-res) can
    # corrupt MKL's thread-local state and crash with an access violation.
    # This form uses only element-wise ops which are safe under any
    # BLAS backend and are essentially the same speed for a 3x3 matrix.
    R = rgb01[..., 0]; G = rgb01[..., 1]; B = rgb01[..., 2]
    M = _M_rgb2xyz
    X = M[0,0]*R + M[0,1]*G + M[0,2]*B
    Y = M[1,0]*R + M[1,1]*G + M[1,2]*B
    Z = M[2,0]*R + M[2,1]*G + M[2,2]*B
    return np.stack([X, Y, Z], axis=-1).astype(np.float32, copy=False)

def _np_xyz_to_rgb(xyz):
    # See _np_rgb_to_xyz for why this avoids `@` / BLAS matmul.
    X = xyz[..., 0]; Y = xyz[..., 1]; Z = xyz[..., 2]
    M = _M_xyz2rgb
    R = M[0,0]*X + M[0,1]*Y + M[0,2]*Z
    G = M[1,0]*X + M[1,1]*Y + M[1,2]*Z
    B = M[2,0]*X + M[2,1]*Y + M[2,2]*Z
    out = np.stack([R, G, B], axis=-1).astype(np.float32, copy=False)
    return np.clip(out, 0.0, 1.0)

def _f_lab_np(t):
    return np.where(t > _delta3, np.cbrt(t), (t / (3*_delta*_delta)) + (4.0/29.0))

def _f_lab_inv_np(ft):
    return np.where(ft > _delta, ft**3, 3*_delta*_delta*(ft - 4.0/29.0))

def _np_xyz_to_lab(xyz):
    fx = _f_lab_np(xyz[...,0]/_Xn)
    fy = _f_lab_np(xyz[...,1]/_Yn)
    fz = _f_lab_np(xyz[...,2]/_Zn)
    return np.stack([116*fy-16, 500*(fx-fy), 200*(fy-fz)], axis=-1).astype(np.float32)

def _np_lab_to_xyz(lab):
    L, a, b = lab[...,0], lab[...,1], lab[...,2]
    fy = (L+16)/116.0
    X = _Xn * _f_lab_inv_np(fy + a/500.0)
    Y = _Yn * _f_lab_inv_np(fy)
    Z = _Zn * _f_lab_inv_np(fy - b/200.0)
    return np.stack([X,Y,Z], axis=-1).astype(np.float32)

def _np_rgb_to_hsv(rgb01):
    r,g,b = rgb01[...,0], rgb01[...,1], rgb01[...,2]
    cmax = np.maximum.reduce([r,g,b])
    cmin = np.minimum.reduce([r,g,b])
    delta = cmax - cmin
    H = np.zeros_like(cmax, dtype=np.float32)
    mask = delta != 0
    mr = mask & (cmax==r); mg = mask & (cmax==g); mb = mask & (cmax==b)
    H[mr] = ((g[mr]-b[mr])/delta[mr]) % 6.0
    H[mg] = (b[mg]-r[mg])/delta[mg] + 2.0
    H[mb] = (r[mb]-g[mb])/delta[mb] + 4.0
    H = (H * 60.0).astype(np.float32)
    S = np.zeros_like(cmax, dtype=np.float32)
    nz = cmax != 0
    S[nz] = (delta[nz]/cmax[nz]).astype(np.float32)
    return np.stack([H, S, cmax.astype(np.float32)], axis=-1)

def _np_hsv_to_rgb(hsv):
    H,S,V = hsv[...,0], hsv[...,1], hsv[...,2]
    C = V*S; hh = (H/60.0) % 6.0; X = C*(1-np.abs(hh%2-1)); m = V-C
    z = np.zeros_like(H, dtype=np.float32)
    def _sel(a,b,c,d,e,f):
        return np.where((0<=hh)&(hh<1),a,np.where((1<=hh)&(hh<2),b,
               np.where((2<=hh)&(hh<3),c,np.where((3<=hh)&(hh<4),d,
               np.where((4<=hh)&(hh<5),e,f)))))
    r = _sel(C,X,z,z,X,C); g = _sel(X,C,C,X,z,z); b = _sel(z,z,X,C,C,X)
    return np.clip(np.stack([r+m,g+m,b+m],axis=-1), 0,1).astype(np.float32)


# ── Worker thread (unchanged) ─────────────────────────────────────────────────

class _CurvesWorker(QThread):
    done = pyqtSignal(object)

    def __init__(self, image01, luts, invoker=None):
        super().__init__()
        self.image01 = np.ascontiguousarray(image01.astype(np.float32, copy=False))
        self._legacy_single = False
        self._invoker = None

        if isinstance(luts, str):
            mode_str = luts
            lut01 = np.ascontiguousarray(invoker.astype(np.float32, copy=False))
            key = {"K (Brightness)":"K","K":"K","R":"R","G":"G","B":"B"}.get(mode_str, "K")
            self.luts = {key: lut01}
            self._legacy_single = True
            return

        if isinstance(luts, np.ndarray):
            self.luts = {"K": np.ascontiguousarray(luts.astype(np.float32, copy=False))}
            self._legacy_single = True
            return

        self.luts = {k: np.ascontiguousarray(v.astype(np.float32, copy=False))
                     for k, v in luts.items()}
        self._invoker = invoker

    def run(self):
        try:
            if self._legacy_single:
                out = self.image01
                if out.ndim == 2 or (out.ndim == 3 and out.shape[2] == 1):
                    lut = (self.luts.get("K") or self.luts.get("R")
                           or self.luts.get("G") or self.luts.get("B"))
                    if lut is not None:
                        idx = np.clip((out*(len(lut)-1)).astype(np.int32), 0, len(lut)-1)
                        out = lut[idx]
                    self.done.emit(out.astype(np.float32, copy=False))
                    return
                out = out.copy()
                lutK = self.luts.get("K")
                for ci, k in enumerate(("R","G","B")):
                    lut = self.luts.get(k, lutK)
                    if lut is not None:
                        idx = np.clip((out[...,ci]*(len(lut)-1)).astype(np.int32), 0, len(lut)-1)
                        out[...,ci] = lut[idx]
                self.done.emit(out.astype(np.float32, copy=False))
                return

            if self._invoker is None:
                out = self.image01
                self.done.emit(out)
                return
            out = self._invoker._apply_all_curves_once(self.image01, self.luts)
            self.done.emit(out)
        finally:
            self.image01 = None  # drop full-frame working copy ASAP


# ── CurvesDialogPro (unchanged except CommaToDotLineEdit removed — unused) ────

class CommaToDotLineEdit(QLineEdit):
    def keyPressEvent(self, event: QKeyEvent):
        if event.text() == "," and not (event.modifiers() & Qt.KeyboardModifier.ControlModifier):
            event = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Period, event.modifiers(), ".")
        super().keyPressEvent(event)


class _DetachedCurvePanel(QWidget):
    """Top-level window that hosts the curves editing panel when popped out.

    Closing it (via the window controls) is routed back to the owning dialog
    through ``closed`` so the panel is re-docked rather than destroyed.
    """
    closed = pyqtSignal()

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.setWindowFlag(Qt.WindowType.Window, True)
        self.setWindowTitle(title)
        self._v = QVBoxLayout(self)
        self._v.setContentsMargins(6, 6, 6, 6)
        self._v.setSpacing(4)

    def set_panel(self, w: QWidget):
        self._v.addWidget(w)

    def closeEvent(self, ev):
        # The owner's slot reparents the panel out synchronously, then
        # deletes this (now-empty) window.
        self.closed.emit()
        super().closeEvent(ev)


class CurvesDialogPro(QDialog):
    def __init__(self, parent, document):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Curves Editor"))
        self.setWindowFlag(Qt.WindowType.Window, True)
        import platform
        if platform.system() == "Darwin":
            self.setWindowFlag(Qt.WindowType.Tool, True)
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setModal(False)
        self._main = parent
        self.doc = document
        # Only swap-state IDs and object identities: no extra full-size image copies.
        self._curves_undo = []
        self._undo_doc = None
        # The doc.image buffer our working copy was last synced from, and a
        # guard so our own Apply / Undo Apply don't trigger a reload of
        # themselves through doc.changed.
        self._synced_src = None
        self._own_doc_edit = False
        self._follow_conn = False
        if hasattr(self._main, "currentDocumentChanged"):
            try:
                self._main.currentDocumentChanged.connect(self._on_active_doc_changed)
                self._follow_conn = True
            except Exception:
                pass
        try:
            self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        except Exception:
            pass
        self.finished.connect(self._cleanup_connections)
        self._preview_img  = None
        self._full_img     = None
        self._pix          = None
        self._zoom         = 0.25
        self._panning      = False
        self._pan_start    = QPointF()
        self._did_initial_fit  = False
        self._apply_when_ready = False
        self._preview_orig = None
        self._preview_proc = None
        self._show_proc    = False
        self._cdf          = None
        self._cdf_bins     = 1024
        self._cdf_total    = 0
        self._curve_debounce_ms = 120
        self._curve_debounce    = QTimer(self)
        self._curve_debounce.setSingleShot(True)
        self._curve_debounce.timeout.connect(self._rebuild_preview_from_curve_debounced)
        self._curve_gen        = 0
        # ---- lazy background full-resolution cache ----
        # _full_cache holds the post-mask-blend full-res result for the
        # state described by _full_cache_sig; _apply() serves it instantly
        # when the current signature matches. At most one worker runs at a
        # time; the newest requested signature is kept in _pending_sig.
        self._full_cache      = None
        self._full_cache_sig  = None
        self._bg_worker       = None
        self._bg_worker_sig   = None
        self._pending_sig     = None
        self._pending_luts    = None
        self._full_bg_enabled = QSettings().value('curves/full_resolution_background', False, type=bool)
        self._status_base     = ""   # main status text
        self._status_bg       = ""   # live background/full-res indicator
        self._clip_scale       = 1.0
        self._cdf_total_full   = 0
        self._cdf_total_preview = 0
        self._popout_win = None   # detached curve-panel window, when popped out

        # --- UI ---
        main = QVBoxLayout(self)
        top  = QHBoxLayout()

        # The whole left column lives in a container widget so it can be
        # detached into a resizable pop-out window and re-attached later.
        self.curve_panel = QWidget(self)
        left = QVBoxLayout(self.curve_panel)
        left.setContentsMargins(0, 0, 0, 0)
        self._panel_layout = left

        # Header: detach / re-attach the curve-editing panel.
        popout_row = QHBoxLayout()
        popout_row.setContentsMargins(0, 0, 0, 0)
        self.btn_popout = QToolButton(self)
        self.btn_popout.setText(self.tr("⤢  Pop Out"))
        self.btn_popout.setToolTip(self.tr(
            "Detach the curve editor into its own resizable window.\n"
            "Its size and position are remembered between sessions."))
        self.btn_popout.clicked.connect(self._toggle_popout)
        popout_row.addStretch(1)
        popout_row.addWidget(self.btn_popout)
        left.addLayout(popout_row)

        self.editor = CurveEditor(self)
        # Docked: no stretch — the grid stays at its natural ~square size and
        # the trailing spacer (added after the buttons) absorbs slack. Popped
        # out: _apply_panel_expand() flips the stretch so the grid fills the
        # window. See _apply_panel_expand().
        left.addWidget(self.editor, 0)
        self.editor.setToolTip(self.tr(
            "Horizontal = input level, vertical = output. Click an empty spot to add a point and drag it; "
            "right-click or double-click a point (or hover it and press Delete) to remove it."))

        # Visible how-to: the grid's mouse actions are otherwise undiscoverable.
        self._lbl_curve_howto = QLabel(self.tr(
            "Click the grid to add a point, drag to move it. Right-click or double-click a point "
            "(or hover it and press Delete) to remove it. Ctrl+click (Cmd+click on a Mac) the grid to "
            "spread the points around a pivot. Double-click the preview image to add a point at that "
            "pixel's level."))
        self._lbl_curve_howto.setWordWrap(True)
        soft_text(self._lbl_curve_howto, "font-size: 11px;")
        left.addWidget(self._lbl_curve_howto)

        # --- numeric editor for the selected curve point (X/Y in 0..1) ------
        self._suppress_pt_spin = False
        pt_row = QHBoxLayout()
        pt_tip = self.tr(
            "Exact input (X) and output (Y) level, 0–1, of the selected point. "
            "Click a point on the grid first; type a value and press Enter.")
        lbl_pt = QLabel(self.tr("Point:"))
        lbl_pt.setToolTip(pt_tip)
        pt_row.addWidget(lbl_pt)
        pt_row.addWidget(QLabel("X"))
        self.pt_x = QDoubleSpinBox()
        self.pt_x.setRange(0.0, 1.0); self.pt_x.setDecimals(4)
        self.pt_x.setSingleStep(0.001); self.pt_x.setKeyboardTracking(True)
        self.pt_x.setEnabled(False)
        self.pt_x.setToolTip(pt_tip)
        pt_row.addWidget(self.pt_x)
        pt_row.addWidget(QLabel("Y"))
        self.pt_y = QDoubleSpinBox()
        self.pt_y.setRange(0.0, 1.0); self.pt_y.setDecimals(4)
        self.pt_y.setSingleStep(0.001); self.pt_y.setKeyboardTracking(True)
        self.pt_y.setEnabled(False)
        self.pt_y.setToolTip(pt_tip)
        pt_row.addWidget(self.pt_y)
        self._pt_hint = QLabel("")
        self._pt_hint.setStyleSheet("color: gray;")
        pt_row.addWidget(self._pt_hint)
        pt_row.addStretch(1)
        left.addLayout(pt_row)
        self._pt_pending = {}
        self._pt_debounce = QTimer(self)
        self._pt_debounce.setSingleShot(True)
        self._pt_debounce.timeout.connect(self._flush_point_edits)
        self.pt_x.valueChanged.connect(lambda v: self._on_point_spin_changed("x", v))
        self.pt_y.valueChanged.connect(lambda v: self._on_point_spin_changed("y", v))
        self.pt_x.editingFinished.connect(self._on_point_spin_committed)
        self.pt_y.editingFinished.connect(self._on_point_spin_committed)
        # compact: CurvesDialogPro already reports clipping per channel with
        # counts in lbl_status, so the widget's own readout is redundant.
        self.hist = StretchCurveView(self, compact=True)
        self.hist.setMinimumHeight(190)
        self.hist.setMaximumHeight(240)
        self.hist.canvas.setToolTip(self.tr(
            "Histogram before (faint) and after (bright) the curves, with the active curve drawn over it. "
            "Scroll the wheel over it to zoom the horizontal axis. Double-click it (or Ctrl+click, "
            "Cmd+click on a Mac) to add a curve point at that level."))
        # The canvas's double-click / Ctrl+click pick (GHS uses it for its pivot)
        # adds a curve point here.
        self.hist.pivotPicked.connect(self._on_hist_level_picked)
        left.addWidget(self.hist, 0)

        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)

        row1 = QHBoxLayout()
        for m in ("K (Brightness)", "R", "G", "B"):
            rb = QRadioButton(m, self)
            if m == "K (Brightness)":
                rb.setChecked(True)
            self.mode_group.addButton(rb)
            row1.addWidget(rb)

        row2 = QHBoxLayout()
        for m in ("L*", "a*", "b*", "Chroma", "Saturation"):
            rb = QRadioButton(m, self)
            self.mode_group.addButton(rb)
            row2.addWidget(rb)

        left.addLayout(row1)
        left.addLayout(row2)

        # Keyed on the untranslated button text, as _mode_key_map is.
        _mode_tips = {
            "K (Brightness)": self.tr("One curve applied to R, G and B together."),
            "R": self.tr("Curve for the red channel only."),
            "G": self.tr("Curve for the green channel only."),
            "B": self.tr("Curve for the blue channel only."),
            "L*": self.tr("Lightness (CIELAB): changes brightness without shifting color."),
            "a*": self.tr("Red–green axis (CIELAB). Raise the curve toward red/magenta, lower it toward green. "
                          "The horizontal axis is the pixel's current a*, not its brightness; neutral is the center."),
            "b*": self.tr("Yellow–blue axis (CIELAB). Raise the curve toward yellow, lower it toward blue. "
                          "The horizontal axis is the pixel's current b*, not its brightness; neutral is the center."),
            "Chroma": self.tr("Colorfulness (CIELAB). Raise for stronger color with the hue unchanged, "
                              "lower toward gray."),
            "Saturation": self.tr("HSV saturation. Raise for more vivid color, lower toward gray."),
        }
        for b in self.mode_group.buttons():
            _t = _mode_tips.get(b.text())
            if _t:
                b.setToolTip(_t)

        self._mode_key_map = {
            "K (Brightness)":"K", "R":"R", "G":"G", "B":"B",
            "L*":"L*", "a*":"a*", "b*":"b*", "Chroma":"Chroma", "Saturation":"Saturation"
        }
        self._curves_store     = {k: [(0.0,0.0),(1.0,1.0)] for k in self._mode_key_map.values()}
        self._current_mode_key = "K"

        for b in self.mode_group.buttons():
            b.toggled.connect(self._on_mode_toggled)

        rowp = QHBoxLayout()
        self.btn_presets = QToolButton(self)
        self.btn_presets.setText(self.tr("Presets"))
        self.btn_presets.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.btn_presets.setToolTip(self.tr(
            "Built-in curve shapes (S-curves, lift or crush shadows, highlight roll-off, ...) "
            "and the presets you saved."))
        rowp.addWidget(self.btn_presets)

        self.btn_save_preset = QToolButton(self)
        self.btn_save_preset.setText(self.tr("Save as Preset..."))
        self.btn_save_preset.setToolTip(self.tr(
            "Saves the curves of every channel under a name. It then appears under Presets > Custom."))
        self.btn_save_preset.clicked.connect(self._save_current_as_preset)
        rowp.addWidget(self.btn_save_preset)
        left.addLayout(rowp)

        self.lbl_status = QLabel("", self)
        self.lbl_status.setStyleSheet("color: gray;")

        rowb = QHBoxLayout()
        self.btn_preview = QToolButton(self)
        self.btn_preview.setText(self.tr("Toggle Preview"))
        self.btn_preview.setCheckable(True)
        self.btn_preview.setToolTip(self.tr(
            "Switches the preview between the curves result (on) and the original image (off)."))
        self.btn_apply   = QPushButton(self.tr("Apply to Document"))
        self.btn_apply.setToolTip(self.tr(
            "Applies the curves of all channels to the image (only the masked area if it has an active mask). "
            "The window stays open with the curves reset, so you can keep refining."))
        self.btn_undo = QToolButton(self)
        self.btn_undo.setText(self.tr("Undo Apply"))
        self.btn_undo.setToolTip(self.tr("Undo the last Apply made in this Curves window only"))
        self.btn_undo.setEnabled(False)
        self.btn_reset   = QToolButton()
        self.btn_reset.setText(self.tr("Reset"))
        rowb.addWidget(self.btn_preview)
        rowb.addWidget(self.btn_apply)
        rowb.addWidget(self.btn_undo)
        rowb.addWidget(self.btn_reset)
        left.addLayout(rowb)
        self.chk_full_bg = QCheckBox(self.tr('Precompute full resolution (uses more RAM)'), self)
        self.chk_full_bg.setChecked(self._full_bg_enabled)
        self.chk_full_bg.setToolTip(self.tr(
            "Works out the full-size result in the background while you edit, so Apply is instant. "
            "Off: Apply computes it when clicked, which takes a moment on large images."))
        self.chk_full_bg.toggled.connect(self._toggle_full_background)
        left.addWidget(self.chk_full_bg)

        # Trailing slack: when docked this absorbs leftover vertical space so
        # the grid stays square and the controls hug it. When popped out we
        # zero this and stretch the editor instead (see _apply_panel_expand).
        self._panel_slack_index = left.count()
        left.addStretch(1)

        # ── Drag-to-canvas grip (PI-style "new instance") ─────────────────
        # After the stretch → pins to the lower-left corner.
        # Deferred import avoids any shortcuts.py <-> curve_editor_pro cycle.
        from setiastro.saspro.shortcuts import PresetDragHandle
        from setiastro.saspro.help_support import make_help_button
        try:
            from setiastro.saspro.resources import curves_path
            _cv_icon = QIcon(curves_path)
        except Exception:
            _cv_icon = QIcon()

        drag_row = QHBoxLayout()
        drag_row.setContentsMargins(0, 0, 0, 0)
        self.preset_drag_handle = PresetDragHandle(
            "curves",
            self._curves_params,
            icon=_cv_icon,
            tooltip=self.tr(
                "Drag to the canvas to create a Curves shortcut with all current channel curves baked in. "
                "Drop it on an image instead to apply them there without opening this window."
            ),
            parent=self,
        )
        drag_row.addWidget(self.preset_drag_handle)
        drag_row.addStretch(1)
        self.btn_help = make_help_button("curves", self)
        drag_row.addWidget(self.btn_help)
        left.addLayout(drag_row)

        self._top_row = top
        top.addWidget(self.curve_panel, 0)

        # Shown in the dialog's left slot while the panel is detached, so the
        # window isn't confusingly empty and there's a way to re-attach from here.
        self._popout_placeholder = QWidget(self)
        _ph = QVBoxLayout(self._popout_placeholder)
        _ph.setContentsMargins(12, 12, 12, 12)
        _ph.addStretch(1)
        _ph_lbl = QLabel(self.tr("Curve editor is in a separate window."))
        _ph_lbl.setStyleSheet("color: gray;")
        _ph_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._btn_popin_here = QPushButton(self.tr("⤡  Pop editor back in"))
        self._btn_popin_here.clicked.connect(self._pop_in_panel)
        _ph.addWidget(_ph_lbl)
        _ph.addWidget(self._btn_popin_here, 0, Qt.AlignmentFlag.AlignCenter)
        _ph.addStretch(1)
        self._popout_placeholder.setVisible(False)

        right = QVBoxLayout()
        zoombar = QHBoxLayout()
        zoombar.addStretch(1)
        self.btn_zoom_out = themed_toolbtn("zoom-out",      self.tr("Zoom Out"))
        self.btn_zoom_in  = themed_toolbtn("zoom-in",       self.tr("Zoom In"))
        self.btn_zoom_fit = themed_toolbtn("zoom-fit-best", self.tr("Fit to Preview"))
        zoombar.addWidget(self.btn_zoom_out)
        zoombar.addWidget(self.btn_zoom_in)
        zoombar.addWidget(self.btn_zoom_fit)
        right.addLayout(zoombar)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.scroll.viewport().installEventFilter(self)
        self.label = ImageLabel(self)
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label.mouseMoved.connect(self._on_preview_mouse_moved)
        self.label.installEventFilter(self)
        self.label.setToolTip(self.tr(
            "Hover to see a pixel's values and where it sits on the curve. Double-click a pixel to add "
            "a curve point at its level. Drag to pan; scroll to zoom (hold Ctrl, Cmd on a Mac, for "
            "bigger steps)."))
        self.scroll.setWidget(self.label)
        right.addWidget(self.scroll, 1)
        top.addLayout(right, 1)
        main.addLayout(top, 1)

        sep = QFrame(self)
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setFrameShadow(QFrame.Shadow.Sunken)
        main.addWidget(sep)

        status_row = QHBoxLayout()
        self.lbl_status = QLabel("", self)
        self.lbl_status.setObjectName("curvesStatus")
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.lbl_status.setStyleSheet("color: #bbb;")
        line_h = self.fontMetrics().height()
        self.lbl_status.setMaximumHeight(int(line_h * 2.2))
        self.lbl_status.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        status_row.addWidget(self.lbl_status, 1)
        main.addLayout(status_row, 0)

        # wire
        self.btn_preview.clicked.connect(self._run_preview)
        self.btn_preview.toggled.connect(self._toggle_preview)
        self.btn_apply.clicked.connect(self._apply)
        self.btn_undo.clicked.connect(self._undo_curves_apply)
        self.btn_reset.clicked.connect(self._reset_curve)
        self.btn_zoom_out.clicked.connect(lambda: self._set_zoom(self._zoom / 1.25))
        self.btn_zoom_in.clicked.connect(lambda: self._set_zoom(self._zoom * 1.25))
        self.btn_zoom_fit.clicked.connect(self._fit)

        self._bind_undo_document(self.doc)
        self.editor.setPreviewCallback(self._on_editor_curve_changed)
        self.editor.pointSelected.connect(self._on_editor_point_selected)
        self.editor.selectionCleared.connect(self._on_editor_selection_cleared)
        self._load_from_doc()
        QTimer.singleShot(0, self._fit_after_load)
        self.editor.setSymmetryCallback(self._on_symmetry_pick)
        self.btn_preview.setChecked(True)

        self.main_window = self._find_main_window()
        self.source_view = None
        try:
            if hasattr(self.parent(), "view"):
                self.source_view = self.parent().view
            elif hasattr(self.parent(), "doc_view"):
                self.source_view = self.parent().doc_view
        except Exception:
            pass

        self._rebuild_presets_menu()

        # Factory defaults for Reset (the curves themselves are reset by
        # _reset_curve). Left alone: Toggle Preview, the histogram's Log scale
        # and the selected-point X/Y readout. chk_full_bg is built from a
        # saved setting, so Reset sets it to its default (off) explicitly.
        self._factory = snapshot_controls(self, exclude=(
            self.btn_preview, self.hist, self.pt_x, self.pt_y, self.chk_full_bg))

    # ── all methods below are identical to the original ──────────────────────
    # (only the CurveEditor widget changed; dialog logic is untouched)

    def _on_editor_point_selected(self, x, y, is_black, is_white):
        self._suppress_pt_spin = True
        try:
            self.pt_x.setEnabled(True)
            self.pt_y.setEnabled(True)
            self.pt_x.setValue(float(x))
            self.pt_y.setValue(float(y))
        finally:
            self._suppress_pt_spin = False
        if is_black:
            self._pt_hint.setText(self.tr("black point (locks to x=0 or y=0)"))
        elif is_white:
            self._pt_hint.setText(self.tr("white point (locks to x=1 or y=1)"))
        else:
            self._pt_hint.setText("")

    def _on_editor_selection_cleared(self):
        self._suppress_pt_spin = True
        try:
            self.pt_x.setEnabled(False)
            self.pt_y.setEnabled(False)
            self._pt_hint.setText("")
        finally:
            self._suppress_pt_spin = False

    def _on_point_spin_changed(self, axis, value):
        if getattr(self, "_suppress_pt_spin", False):
            return
        # Debounce: apply ~0.5s after typing stops, so you don't have to tab
        # out to commit. Enter / focus-out still applies immediately below.
        self._pt_pending.pop(axis, None)
        self._pt_pending[axis] = float(value)
        self._pt_debounce.start(500)

    def _flush_point_edits(self):
        if not self._pt_pending:
            return
        pend = self._pt_pending
        self._pt_pending = {}
        for axis, value in pend.items():
            self.editor.set_selected_coord(axis, value)

    def _on_point_spin_committed(self):
        # Enter / focus-out: apply now instead of waiting for the debounce.
        self._pt_debounce.stop()
        self._flush_point_edits()

    def _on_editor_curve_changed(self, _lut8=None):
        try:
            self._curves_store[self._current_mode_key] = self._editor_points_norm()
        except Exception:
            pass
        self._refresh_overlays()
        self._curve_gen += 1
        self._invalidate_full_cache()
        self._curve_debounce.start(self._curve_debounce_ms)

    def _rebuild_preview_from_curve_debounced(self):
        if self._preview_orig is None and self._preview_img is None:
            return
        # The full-resolution result is optional; keep preview inexpensive.
        if self._full_bg_enabled:
            self._schedule_full_bg()
        if not getattr(self, "btn_preview", None) or not self.btn_preview.isChecked():
            return
        self._quick_preview()

    def _active_mode_key(self) -> str:
        for b in self.mode_group.buttons():
            if b.isChecked():
                return self._mode_key_map.get(b.text(), "K")
        return "K"

    def _editor_points_norm(self):
        return self._collect_points_norm_from_editor()

    def _editor_set_from_norm(self, ptsN):
        pts_scene = _points_norm_to_scene(ptsN)
        # separate endpoints from interior handles
        eps_thresh = 1e-6
        # the two scene endpoints should be closest to (0,360) and (360,0)
        # Just pass interior handles to setControlHandles; endpoints are fixed
        filt = [(x, y) for (x, y) in pts_scene if x > eps_thresh and x < 360 - eps_thresh]
        # Also push endpoints if they've been moved (black/white clipping)
        # Find the scene points nearest to x=0 and x=360
        sorted_pts = sorted(pts_scene, key=lambda t: t[0])
        if sorted_pts:
            bx, by = sorted_pts[0]
            wx, wy = sorted_pts[-1]
            # Update editor endpoints
            self.editor._pts[0]  = [float(bx), float(by)]
            self.editor._pts[-1] = [float(wx), float(wy)]
        self.editor.setControlHandles(filt)
        self.editor.updateCurve()

    def _on_mode_toggled(self, checked: bool):
        if not checked:
            return
        prev = self._current_mode_key
        try:
            self._curves_store[prev] = self._editor_points_norm()
        except Exception:
            pass
        key = self._active_mode_key()
        self._current_mode_key = key
        try:
            self.hist.set_channel(key)
        except Exception:
            pass
        self._editor_set_from_norm(self._curves_store.get(key, [(0.0,0.0),(1.0,1.0)]))
        self._refresh_overlays()
        self._quick_preview()

    def _refresh_overlays(self):
        overlays = {}
        for key, ptsN in self._curves_store.items():
            if not ptsN:
                continue
            pts_scene = _points_norm_to_scene(ptsN)
            overlays[key] = pts_scene
        self.editor.setOverlayCurves(overlays, self._current_mode_key)

    # ── Detachable curve panel (pop-out / pop-in) ────────────────────
    _POPOUT_GEOM_KEY  = "ui/curves_dialog/popout_geometry"
    _POPOUT_STATE_KEY = "ui/curves_dialog/popout_active"

    def _apply_panel_expand(self, expand: bool):
        """Toggle whether the curve grid fills its container.

        Popped out (expand=True): the editor takes the slack so the grid grows
        with the window. Docked (expand=False): the editor stays at its natural
        ~square size and the trailing spacer takes the slack instead.
        """
        lay = getattr(self, "_panel_layout", None)
        if lay is None:
            return
        try:
            lay.setStretchFactor(self.editor, 1 if expand else 0)
        except Exception:
            pass
        try:
            idx = getattr(self, "_panel_slack_index", None)
            if idx is not None:
                lay.setStretch(idx, 0 if expand else 1)
        except Exception:
            pass
        try:
            lay.activate()
        except Exception:
            pass

    def _toggle_popout(self):
        if getattr(self, "_popout_win", None) is None:
            self._pop_out_panel()
        else:
            self._pop_in_panel()

    def _pop_out_panel(self, *, restore_geometry: bool = True):
        if getattr(self, "_popout_win", None) is not None:
            self._popout_win.raise_(); self._popout_win.activateWindow()
            return

        win = _DetachedCurvePanel(self.tr("Curves — Editor"), self)
        win.closed.connect(self._pop_in_panel)

        # Swap the panel out of the dialog; drop the placeholder into its slot.
        self._top_row.removeWidget(self.curve_panel)
        self._top_row.insertWidget(0, self._popout_placeholder)
        self._popout_placeholder.setVisible(True)

        win.set_panel(self.curve_panel)      # reparents the panel into the window
        self.curve_panel.setVisible(True)
        self._popout_win = win
        self._apply_panel_expand(True)       # let the grid fill the window

        if not (restore_geometry and self._restore_popout_geometry(win)):
            win.resize(860, 780)
        self._set_popout_active(True)
        self._sync_popout_buttons()

        win.show(); win.raise_(); win.activateWindow()

    def _pop_in_panel(self):
        win = getattr(self, "_popout_win", None)
        if win is None:
            return
        self._popout_win = None
        try: win.closed.disconnect(self._pop_in_panel)
        except Exception: pass

        self._save_popout_geometry(win)
        self._set_popout_active(False)

        # Reattach the panel where it lives in the dialog.
        self._top_row.removeWidget(self._popout_placeholder)
        self._popout_placeholder.setVisible(False)
        self._top_row.insertWidget(0, self.curve_panel)   # reparents back to dialog
        self.curve_panel.setVisible(True)
        self._apply_panel_expand(False)   # back to natural ~square size

        self._sync_popout_buttons()

        win.hide()
        win.deleteLater()

    def _sync_popout_buttons(self):
        out = getattr(self, "_popout_win", None) is not None
        try:
            self.btn_popout.setText(self.tr("⤡  Pop In") if out else self.tr("⤢  Pop Out"))
        except Exception:
            pass

    def _restore_popout_geometry(self, win) -> bool:
        try:
            g = QSettings().value(self._POPOUT_GEOM_KEY, None, type=QByteArray)
            if g and isinstance(g, QByteArray) and not g.isEmpty():
                return bool(win.restoreGeometry(g))
        except Exception:
            pass
        return False

    def _save_popout_geometry(self, win):
        try:
            if win is not None:
                QSettings().setValue(self._POPOUT_GEOM_KEY, win.saveGeometry())
        except Exception:
            pass

    def _set_popout_active(self, active: bool):
        try:
            QSettings().setValue(self._POPOUT_STATE_KEY, bool(active))
        except Exception:
            pass

    _GEOM_KEY = "ui/curves_dialog/geometry"

    def _restore_window_geometry(self):
        try:
            s = QSettings()
            g = s.value(self._GEOM_KEY, None, type=QByteArray)
            if g and isinstance(g, QByteArray) and not g.isEmpty():
                self.restoreGeometry(g)
        except Exception:
            pass

    def _save_window_geometry(self):
        try:
            s = QSettings()
            s.setValue(self._GEOM_KEY, self.saveGeometry())
        except Exception:
            pass

    def _lut01_from_points_norm(self, ptsN, size=65536):
        pts_scene = _points_norm_to_scene(ptsN)
        if len(pts_scene) < 2:
            return np.linspace(0.0, 1.0, size, dtype=np.float32)
        xs = np.array([p[0] for p in pts_scene], dtype=np.float64)
        ys = np.array([p[1] for p in pts_scene], dtype=np.float64)
        if np.any(np.diff(xs) <= 0):
            xs += np.linspace(0, 1e-3, len(xs), dtype=np.float64)
        ys = 360.0 - ys
        inp = np.linspace(0.0, 360.0, size, dtype=np.float64)
        try:
            f   = PchipInterpolator(xs, ys, extrapolate=True)
            out = f(inp)
        except Exception:
            out = np.interp(inp, xs, ys)
        return np.clip(out / 360.0, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def _is_identity_pts(pts):
        return (isinstance(pts, (list, tuple)) and len(pts) == 2
                and tuple(pts[0]) == (0.0, 0.0) and tuple(pts[1]) == (1.0, 1.0))

    def _build_all_active_luts(self):
        luts: dict[str, np.ndarray] = {}
        active_key = self._current_mode_key
        # An untouched (straight-line) curve is the identity, but a 65536-entry
        # LUT is not: it floors every value onto a 16-bit grid (and L*/a*/b*
        # identities add a Lab round trip). Skip identities so channels the
        # user never curved keep full 32-bit float precision.
        try:
            active_identity = self._is_identity_pts(self._editor_points_norm())
        except Exception:
            active_identity = False
        fn = getattr(self.editor, "getCurveFunction", None)
        if callable(fn) and not active_identity:
            f = fn()
            if f is not None:
                luts[active_key] = build_curve_lut(f, size=65536)
        for key, pts in self._curves_store.items():
            if key == active_key:
                continue
            if self._is_identity_pts(pts):
                continue
            luts[key] = self._lut01_from_points_norm(pts, size=65536)
        return luts

    def _remember_as_last_action(self):
        mw = self._find_main_window()
        if mw is None:
            return
        btn = self.mode_group.checkedButton() if hasattr(self, "mode_group") else None
        mode_label = btn.text() if btn is not None else "K (Brightness)"
        mode_label = _norm_mode(mode_label)
        handles = self.editor.getControlHandles()
        pts_scene = [(float(x), float(y)) for x, y in handles]
        if not pts_scene:
            pts_scene = [(0.0, 360.0), (360.0, 0.0)]
        pts_scene = _sanitize_scene_points(pts_scene)
        core_preset = {"mode": mode_label, "shape": "custom", "amount": 1.0, "points_scene": pts_scene}
        op = None
        try:
            op = self.export_preview_ops()
        except Exception:
            pass
        if op:
            core_preset["_ops"] = op
        try:
            mw._remember_last_headless_command("curves", core_preset, description="Curves")
            source_view = getattr(self, "source_view", None)
            if hasattr(mw, "_update_replay_button"):
                mw._update_replay_button(source_view)
        except Exception as e:
            print("Curves: failed to remember last action:", e)

    def _apply_all_curves_once(self, img01, luts):
        out = img01
        if out.ndim == 2:
            # Mono image: pixel value is intensity. K applies directly.
            # L* is meaningful too — treat the mono value as Y and run it
            # through the Lab lightness nonlinearity, curve, then invert.
            # R/G/B/a*/b*/Chroma/Saturation don't apply to mono and are
            # silently skipped.
            lutK = luts.get("K")
            if lutK is not None:
                out = _np_apply_lut_channel(out, lutK)
            lutL = luts.get("L*")
            if lutL is not None:
                # Y is the mono pixel value (already in [0,1]); Yn = 1 here,
                # so Y/Yn == Y. Convert to L*, curve on L*/100, invert.
                Y = np.clip(out.astype(np.float32, copy=False), 0.0, 1.0)
                fy = _f_lab_np(Y / _Yn)
                Ln = np.clip((116.0 * fy - 16.0) / 100.0, 0.0, 1.0)
                Ln = _np_apply_lut_channel(Ln, lutL)
                fy_new = ((Ln * 100.0) + 16.0) / 116.0
                out = np.clip(_Yn * _f_lab_inv_np(fy_new), 0.0, 1.0)
            return np.clip(out, 0.0, 1.0).astype(np.float32)

        # Mono-as-3D: shape (H, W, 1) — treat as mono. Route through the 2D
        # path (which now handles K and L*) and re-expand to (H, W, 1).
        if out.ndim == 3 and out.shape[2] == 1:
            mono_out = self._apply_all_curves_once(out[..., 0], luts)
            return mono_out[..., None].astype(np.float32, copy=False)

        def _compose(a, b):
            if a is None: return b
            if b is None: return a
            N = len(a)
            return b[np.clip((a*(N-1)).astype(np.int32), 0, N-1)]

        lutK = luts.get("K")
        lutR = _compose(lutK, luts.get("R"))
        lutG = _compose(lutK, luts.get("G"))
        lutB = _compose(lutK, luts.get("B"))

        if lutR is None and lutG is None and lutB is None and lutK is not None:
            out = _np_apply_lut_rgb(out, lutK)
        else:
            out = out.copy()
            for ci, lut in ((0,lutR),(1,lutG),(2,lutB)):
                if lut is not None:
                    out[...,ci] = _np_apply_lut_channel(out[...,ci], lut)
                elif lutK is not None:
                    out[...,ci] = _np_apply_lut_channel(out[...,ci], lutK)

        need_lab = any(k in luts for k in ("L*","a*","b*","Chroma"))
        if need_lab:
            xyz = _np_rgb_to_xyz(out); lab = _np_xyz_to_lab(xyz)
            if "L*" in luts:
                L = np.clip(lab[...,0]/100.0, 0.0, 1.0)
                L = _np_apply_lut_channel(L, luts["L*"]); lab[...,0] = L*100.0
            if "a*" in luts:
                a = lab[...,1]; an = np.clip((a+128.0)/255.0, 0.0, 1.0)
                an = _np_apply_lut_channel(an, luts["a*"]); lab[...,1] = an*255.0-128.0
            if "b*" in luts:
                b = lab[...,2]; bn = np.clip((b+128.0)/255.0, 0.0, 1.0)
                bn = _np_apply_lut_channel(bn, luts["b*"]); lab[...,2] = bn*255.0-128.0
            if "Chroma" in luts:
                a = lab[...,1]; b = lab[...,2]
                C = np.sqrt(a*a+b*b); Cn = np.clip(C/200.0, 0.0, 1.0)
                Cn = _np_apply_lut_channel(Cn, luts["Chroma"]); Cnew = Cn*200.0
                ratio = np.divide(Cnew, C, out=np.ones_like(Cnew), where=(C>0))
                lab[...,1] = a*ratio; lab[...,2] = b*ratio
            out = _np_xyz_to_rgb(_np_lab_to_xyz(lab))

        if "Saturation" in luts:
            hsv = _np_rgb_to_hsv(out)
            S = np.clip(hsv[...,1], 0.0, 1.0)
            hsv[...,1] = _np_apply_lut_channel(S, luts["Saturation"])
            out = _np_hsv_to_rgb(hsv)

        return np.clip(out, 0.0, 1.0).astype(np.float32)

    def _fit_after_load(self, tries=0):
        if self._did_initial_fit or getattr(self, "_memory_released", False):
            return
        # The retries below are lambdas, which Qt still runs after the dialog
        # is deleted (closed within the first few hundred ms): stop there
        # instead of raising RuntimeError into the crash handler's box.
        try:
            from PyQt6 import sip
            if sip.isdeleted(self):
                return
        except Exception:
            pass
        if not self.isVisible():
            QTimer.singleShot(0, lambda: self._fit_after_load(tries))
            return
        pm = self.label.pixmap()
        vp = self.scroll.viewport() if hasattr(self, "scroll") else None
        have_pm    = bool(pm and not pm.isNull())
        have_sizes = bool(vp and vp.width() > 0 and vp.height() > 0)
        if not (self._pix and have_pm and have_sizes):
            if tries < 20:
                QTimer.singleShot(15, lambda: self._fit_after_load(tries+1))
            return
        self._did_initial_fit = True
        self._fit()

    def _capture_view(self):
        try:
            vp = self.scroll.viewport()
            h  = self.scroll.horizontalScrollBar()
            v  = self.scroll.verticalScrollBar()
            lw = max(1, self.label.width())
            lh = max(1, self.label.height())
            cx = h.value() + vp.width()  / 2.0
            cy = v.value() + vp.height() / 2.0
            return float(cx)/float(lw), float(cy)/float(lh), float(self._zoom)
        except Exception:
            return 0.5, 0.5, float(self._zoom)

    def _restore_view(self, fx, fy, zoom):
        self._set_zoom(zoom)
        vp = self.scroll.viewport()
        h  = self.scroll.horizontalScrollBar()
        v  = self.scroll.verticalScrollBar()
        cx = int(round(fx * max(1, self.label.width())))
        cy = int(round(fy * max(1, self.label.height())))
        h.setValue(max(h.minimum(), min(h.maximum(), cx - vp.width()//2)))
        v.setValue(max(v.minimum(), min(v.maximum(), cy - vp.height()//2)))

    def _build_preview_luma_cdf(self):
        img  = self._preview_img
        bins = int(getattr(self, "_cdf_bins", 1024))
        self._cdf_bins = bins
        self._cdf = None; self._cdf_total = 0
        self._cdf_total_preview = 0; self._cdf_total_full = 0; self._clip_scale = 1.0
        if img is None:
            return
        luma = img if img.ndim == 2 else (
            img[...,0] if img.ndim == 3 and img.shape[2] == 1 else
            (0.2126*img[...,0]+0.7152*img[...,1]+0.0722*img[...,2]).astype(np.float32)
        )
        luma = np.clip(luma, 0.0, 1.0)
        hist, _ = np.histogram(luma, bins=bins, range=(0.0,1.0))
        self._cdf = np.cumsum(hist).astype(np.int64)
        self._cdf_total_preview = int(luma.size)
        self._cdf_total = self._cdf_total_preview
        full_pixels = int(self._full_img.shape[0]*self._full_img.shape[1]) \
                      if isinstance(getattr(self,"_full_img",None), np.ndarray) else 0
        if full_pixels <= 0:
            full_pixels = self._cdf_total_preview
        self._cdf_total_full = full_pixels
        self._clip_scale = full_pixels / float(self._cdf_total_preview) if self._cdf_total_preview else 1.0

    def _build_preview_rgb_cdfs(self):
        self._cdf_rgb = None
        img = self._preview_img
        if img is None or not (img.ndim == 3 and img.shape[2] >= 3):
            return
        bins = int(getattr(self, "_cdf_bins", 1024))
        cdfs = {}
        for ci, k in enumerate(("r","g","b")):
            ch = np.clip(img[...,ci].astype(np.float32), 0.0, 1.0)
            h, _ = np.histogram(ch, bins=bins, range=(0.0,1.0))
            cdfs[k] = np.cumsum(h).astype(np.int64)
        cdfs["total_preview"] = int(img[...,0].size)
        self._cdf_rgb = cdfs

    def _on_symmetry_pick(self, u, _v):
        self.editor.redistributeHandlesByPivot(u)
        self._set_status(self.tr("Inflection @ {0}={1:.3f}").format(
            self._current_mode_key, u))
        self._quick_preview()

    def _fit_once(self):
        if not self._did_initial_fit:
            self._fit_after_load(0)

    def showEvent(self, ev):
        super().showEvent(ev)
        if not getattr(self, "_geom_restored", False):
            self._geom_restored = True
            def _after():
                self._restore_window_geometry()
                self._fit()
                # Reopen detached if that's how the user left it last time.
                try:
                    want = QSettings().value(self._POPOUT_STATE_KEY, False, type=bool)
                except Exception:
                    want = False
                if want and getattr(self, "_popout_win", None) is None:
                    self._pop_out_panel(restore_geometry=True)
            QTimer.singleShot(0, _after)
            return
        QTimer.singleShot(0, self._fit_after_load)

    # ── active-channel axis mapping ──────────────────────────────────────
    # Channels whose grid x-axis is NOT tone. For these, a pixel's R/G/B
    # levels say nothing about where it sits on the curve, so any readout or
    # click-to-place has to convert first.
    _COLOUR_AXIS_KEYS = ("L*", "a*", "b*", "Chroma", "Saturation")

    @staticmethod
    def _pixel_rgb(img, ix, iy):
        """(r, g, b) in 0..1 for one pixel; mono is broadcast to all three.
        Returns None if the pixel isn't finite."""
        try:
            if img.ndim == 2:
                r = g = b = float(img[iy, ix])
            elif img.ndim == 3 and img.shape[2] == 1:
                r = g = b = float(img[iy, ix, 0])
            elif img.ndim == 3 and img.shape[2] >= 3:
                r = float(img[iy, ix, 0]); g = float(img[iy, ix, 1]); b = float(img[iy, ix, 2])
            else:
                return None
        except Exception:
            return None
        if not (np.isfinite(r) and np.isfinite(g) and np.isfinite(b)):
            return None
        return (float(np.clip(r, 0.0, 1.0)),
                float(np.clip(g, 0.0, 1.0)),
                float(np.clip(b, 0.0, 1.0)))

    def _axis_value_from_rgb(self, r, g, b) -> float:
        """Where a pixel sits on the ACTIVE channel's x-axis, in 0..1.

        The grid's horizontal axis is whatever the active channel curves:
        tone for K/R/G/B, but a Lab or HSV component for L*/a*/b*/Chroma/
        Saturation. Normalisation here matches _apply_all_curves_once exactly,
        so a point placed at this value lands on the same input the LUT will
        be indexed with.
        """
        key = self._current_mode_key
        if key == "R": return float(np.clip(r, 0.0, 1.0))
        if key == "G": return float(np.clip(g, 0.0, 1.0))
        if key == "B": return float(np.clip(b, 0.0, 1.0))

        if key in ("L*", "a*", "b*", "Chroma"):
            px  = np.array([[[r, g, b]]], dtype=np.float32)
            lab = _np_xyz_to_lab(_np_rgb_to_xyz(px))[0, 0]
            if key == "L*":
                return float(np.clip(float(lab[0]) / 100.0, 0.0, 1.0))
            if key == "a*":
                return float(np.clip((float(lab[1]) + 128.0) / 255.0, 0.0, 1.0))
            if key == "b*":
                return float(np.clip((float(lab[2]) + 128.0) / 255.0, 0.0, 1.0))
            C = float(np.hypot(float(lab[1]), float(lab[2])))
            return float(np.clip(C / 200.0, 0.0, 1.0))

        if key == "Saturation":
            px = np.array([[[r, g, b]]], dtype=np.float32)
            return float(np.clip(float(_np_rgb_to_hsv(px)[0, 0, 1]), 0.0, 1.0))

        # K (brightness) and anything unrecognised: linked RGB -> mean level.
        return float(np.clip((float(r) + float(g) + float(b)) / 3.0, 0.0, 1.0))

    def _on_preview_mouse_moved(self, x, y):
        if self._preview_img is None:
            return
        mapped = self._map_label_xy_to_image_ij(x, y)
        if not mapped:
            self.editor.clearValueLines()
            self.hist.clearValueLines()
            self._set_status("")
            return
        img = self._preview_img
        H, W = img.shape[:2]
        try:
            ix, iy = mapped
            ix = max(0, min(W-1, int(round(ix))))
            iy = max(0, min(H-1, int(round(iy))))
        except Exception:
            self.editor.clearValueLines(); self.hist.clearValueLines()
            self._set_status(""); return

        # The histogram is drawn in R/G/B space whatever channel is active
        # (see _HV_CHANNEL_ALIASES), so it always gets RGB levels. The curve
        # grid's axis follows the active channel, so on L*/a*/b*/Chroma/
        # Saturation it gets a single line at the pixel's actual axis value —
        # RGB lines there would point at unrelated positions.
        key     = self._current_mode_key
        on_axis = key in self._COLOUR_AXIS_KEYS

        if img.ndim == 2 or (img.ndim == 3 and img.shape[2] == 1):
            v = float(img[iy,ix] if img.ndim == 2 else img[iy,ix,0])
            v = float(np.clip(0.0 if not np.isfinite(v) else v, 0.0, 1.0))
            self.hist.updateValueLines(v, 0.0, 0.0, grayscale=True)
            if on_axis:
                av = self._axis_value_from_rgb(v, v, v)
                self.editor.updateValueLines(av, 0.0, 0.0, grayscale=True)
                self._set_status(self.tr("Cursor ({0}, {1})  K: {2:.3f}   {3}: {4:.3f}").format(
                    ix, iy, v, key, av))
            else:
                self.editor.updateValueLines(v, 0.0, 0.0, grayscale=True)
                self._set_status(self.tr("Cursor ({0}, {1})  K: {2:.3f}").format(ix,iy,v))
        else:
            C = img.shape[2]
            r = g = b = 0.0
            if C >= 3:
                r,g,b = img[iy,ix,0], img[iy,ix,1], img[iy,ix,2]
            elif C >= 1:
                r = g = b = img[iy,ix,0]
            r = float(np.clip(r if np.isfinite(r) else 0.0, 0.0, 1.0))
            g = float(np.clip(g if np.isfinite(g) else 0.0, 0.0, 1.0))
            b = float(np.clip(b if np.isfinite(b) else 0.0, 0.0, 1.0))
            self.hist.updateValueLines(r, g, b, grayscale=False)
            if on_axis:
                av = self._axis_value_from_rgb(r, g, b)
                self.editor.updateValueLines(av, 0.0, 0.0, grayscale=True)
                self._set_status(self.tr(
                    "Cursor ({0}, {1})  R: {2:.3f}  G: {3:.3f}  B: {4:.3f}   {5}: {6:.3f}"
                ).format(ix, iy, r, g, b, key, av))
            else:
                self.editor.updateValueLines(r, g, b, grayscale=False)
                self._set_status(self.tr(
                    "Cursor ({0}, {1})  R: {2:.3f}  G: {3:.3f}  B: {4:.3f}"
                ).format(ix, iy, r, g, b))

    def _map_label_xy_to_image_ij(self, x, y):
        if self._pix is None:
            return None
        pm_disp = self.label.pixmap()
        if pm_disp is None or pm_disp.isNull():
            return None
        disp_w = pm_disp.width(); disp_h = pm_disp.height()
        lbl_w  = self.label.width(); lbl_h = self.label.height()
        off_x  = max(0, (lbl_w - disp_w) // 2)
        off_y  = max(0, (lbl_h - disp_h) // 2)
        px = float(x) - float(off_x)
        py = float(y) - float(off_y)
        if px < 0 or py < 0 or px >= disp_w or py >= disp_h:
            return None
        src_w = self._pix.width(); src_h = self._pix.height()
        if src_w <= 0 or src_h <= 0:
            return None
        ix = int(px / (disp_w / float(src_w)))
        iy = int(py / (disp_h / float(src_h)))
        if ix < 0 or iy < 0 or ix >= src_w or iy >= src_h:
            return None
        return ix, iy

    def _scene_to_norm_points(self, pts_scene):
        out = []
        lastx = -1e9
        for (x, y) in sorted(pts_scene, key=lambda t: t[0]):
            x = float(np.clip(x, 0.0, 360.0))
            y = float(np.clip(y, 0.0, 360.0))
            if x <= lastx:
                x = lastx + 1e-3
            lastx = x
            out.append((x/360.0, 1.0-(y/360.0)))
        if not any(abs(px-0.0) < 1e-6 for px,_ in out): out.insert(0,(0.0,0.0))
        if not any(abs(px-1.0) < 1e-6 for px,_ in out): out.append((1.0,1.0))
        return [(float(np.clip(x,0,1)), float(np.clip(y,0,1))) for (x,y) in out]

    def _collect_points_norm_from_editor(self):
        pts_scene = []
        for p in self.editor.end_points + self.editor.control_points:
            pos = p.scenePos()
            pts_scene.append((float(pos.x()), float(pos.y())))
        out = []
        lastx = -1e9
        for (x, y) in sorted(pts_scene, key=lambda t: t[0]):
            x = float(np.clip(x, 0.0, 360.0))
            y = float(np.clip(y, 0.0, 360.0))
            if x <= lastx:
                x = lastx + 1e-3
            lastx = x
            out.append((x/360.0, 1.0-(y/360.0)))
        return [(float(np.clip(x,0,1)), float(np.clip(y,0,1))) for (x,y) in out]

    def _save_current_as_preset(self):
        from setiastro.saspro.widgets.action_prompt import Action, ask_action
        name = ""
        while True:
            name, ok = QInputDialog.getText(self, self.tr("Save Curves Preset"), self.tr("Preset name:"),
                                            QLineEdit.EchoMode.Normal, name)
            if not ok or not name.strip():
                return
            name = name.strip()
            # save_custom_preset replaces a same-named preset (case-insensitive): ask first
            taken = {str(p.get("name", "")).strip().lower() for p in list_custom_presets()}
            if name.lower() not in taken:
                break
            choice = ask_action(
                self, self.tr("Preset Exists"),
                self.tr('A custom preset named "{0}" already exists.').format(name),
                [Action("rename", self.tr("Choose Another Name"), "recommended",
                        self.tr("Keeps the existing preset and asks for a new name.")),
                 Action("overwrite", self.tr("Overwrite"), "risky",
                        self.tr("Replaces the saved preset with these curves. This can't be undone."))])
            if choice == "overwrite":
                break
            if choice != "rename":
                return
        try:
            self._curves_store[self._current_mode_key] = self._editor_points_norm()
        except Exception:
            pass
        modes = {}
        for k, pts in self._curves_store.items():
            if not isinstance(pts, (list,tuple)) or len(pts) < 2:
                continue
            modes[k] = [(float(x),float(y)) for (x,y) in pts]
        preset = {"name":name,"version":2,"kind":"curves_multi",
                  "active":self._current_mode_key,"modes":modes}
        if save_custom_preset(name, preset):
            self._set_status(self.tr('Saved preset "{0}".').format(name))
            self._rebuild_presets_menu()
        else:
            QMessageBox.warning(self, self.tr("Save failed"), self.tr("Could not save preset."))

    def _rebuild_presets_menu(self):
        m = QMenu(self)
        builtins = [
            (self.tr("Linear"),              {"mode":"K (Brightness)","shape":"linear"}),
            (self.tr("S-Curve (mild)"),      {"mode":"K (Brightness)","shape":"s_mild","amount":1.0}),
            (self.tr("S-Curve (medium)"),    {"mode":"K (Brightness)","shape":"s_med","amount":1.0}),
            (self.tr("S-Curve (strong)"),    {"mode":"K (Brightness)","shape":"s_strong","amount":1.0}),
            (self.tr("Lift Shadows"),        {"mode":"K (Brightness)","shape":"lift_shadows","amount":1.0}),
            (self.tr("Crush Shadows"),       {"mode":"K (Brightness)","shape":"crush_shadows","amount":1.0}),
            (self.tr("Fade Blacks"),         {"mode":"K (Brightness)","shape":"fade_blacks","amount":1.0}),
            (self.tr("Rolloff Highlights"),  {"mode":"K (Brightness)","shape":"rolloff_highlights","amount":1.0}),
            (self.tr("Flatten"),             {"mode":"K (Brightness)","shape":"flatten","amount":1.0}),
        ]
        mb = m.addMenu(self.tr("Built-ins"))
        for label, preset in builtins:
            act = mb.addAction(label)
            act.triggered.connect(lambda _=False, p=preset: self._apply_preset_dict(p))
        customs = list_custom_presets()
        if customs:
            mc = m.addMenu(self.tr("Custom"))
            for pp in sorted(customs, key=lambda d: d.get("name","").lower()):
                act = mc.addAction(pp.get("name",self.tr("(unnamed)")))
                act.triggered.connect(lambda _=False, pp=pp: self._apply_preset_dict(pp))
            mc.addSeparator()
            mc.addAction(self.tr("Manage…")).triggered.connect(self._open_manage_customs_dialog)
        else:
            m.addAction(self.tr("(No custom presets yet)")).setEnabled(False)
        self.btn_presets.setMenu(m)

    def _open_manage_customs_dialog(self):
        customs = list_custom_presets()
        if not customs:
            point_at(self.btn_save_preset, self.tr(
                "No custom presets yet. Shape the curves, then click Save as Preset... to keep them."))
            return
        names = [p.get("name","") for p in customs]
        name, ok = QInputDialog.getItem(self, self.tr("Delete Preset"),
                                        self.tr("Choose preset to delete:"), names, 0, False)
        if ok and name:
            from setiastro.saspro.curves_preset import delete_custom_preset
            if delete_custom_preset(name):
                self._rebuild_presets_menu()

    def _bind_undo_document(self, doc):
        """Observe document edits without taking ownership of its pixel buffers."""
        old = self._undo_doc
        if old is not None:
            try:
                old.changed.disconnect(self._on_bound_doc_changed)
            except (TypeError, RuntimeError):
                pass
        self._undo_doc = doc
        if doc is not None:
            try:
                doc.changed.connect(self._on_bound_doc_changed)
            except (AttributeError, TypeError, RuntimeError):
                pass
        self._refresh_curves_undo_button()

    @staticmethod
    def _same_buffer(a, b):
        """True when a and b are the same pixels in memory. ROI preview docs
        return a fresh slice view on every .image access, so identity alone
        would call every access a new image."""
        if a is b:
            return a is not None
        if not (isinstance(a, np.ndarray) and isinstance(b, np.ndarray)):
            return False
        return (a.shape == b.shape and a.dtype == b.dtype and a.strides == b.strides
                and a.__array_interface__["data"][0] == b.__array_interface__["data"][0])

    def _on_bound_doc_changed(self):
        """The document changed. If its pixels were replaced by anything other
        than this dialog (main-window Undo/Redo, another tool), reload, so the
        next Apply works on what the user actually sees rather than silently
        re-committing the pixels they just undid."""
        self._refresh_curves_undo_button()
        if self._own_doc_edit or getattr(self, "_memory_released", False):
            return
        doc = self.doc
        if doc is None or doc is not self._undo_doc:
            return
        img = getattr(doc, "image", None)
        if img is None or self._same_buffer(img, self._synced_src):
            return
        self._curve_debounce.stop()
        self._load_from_doc()
        self._refresh_curves_undo_button()

    def _refresh_curves_undo_button(self):
        """Never enable undo for edits outside this particular Curves dialog."""
        enabled = False
        if self._curves_undo and self.doc is self._undo_doc:
            record = self._curves_undo[-1]
            stack = getattr(self.doc, '_undo', ())
            enabled = bool(
                stack and stack[-1][0] == record[0]
                and stack[-1][2] == 'Curves'
                and id(getattr(self.doc, 'image', None)) == record[1]
            )
        btn = getattr(self, 'btn_undo', None)
        if btn is not None:
            btn.setEnabled(enabled)
        return enabled

    def _undo_curves_apply(self):
        if not self._refresh_curves_undo_button():
            return
        # Stop a queued preview and disregard any in-flight full-res computation.
        self._curve_debounce.stop()
        self._invalidate_full_cache()
        self._own_doc_edit = True
        try:
            name = self.doc.undo()
        finally:
            self._own_doc_edit = False
        if name != 'Curves':
            # Something other than our step was undone: resync to it.
            self._on_bound_doc_changed()
            self._refresh_curves_undo_button()
            return
        self._curves_undo.pop()
        # Undo loads the previous state from swap, so the array identity changes.
        if self._curves_undo:
            previous_sid, _ = self._curves_undo[-1]
            self._curves_undo[-1] = (previous_sid, id(self.doc.image))
        # Restore the editor to the committed pixels and identity curves.
        if hasattr(self.editor, 'clearSymmetryLine'):
            self.editor.clearSymmetryLine()
        self.editor.initCurve()
        for key in self._curves_store:
            self._curves_store[key] = [(0.0, 0.0), (1.0, 1.0)]
        self._load_from_doc()
        self._refresh_overlays()
        self._refresh_curves_undo_button()
        self._set_status(self.tr('Last Curves Apply undone.'))

    def _on_active_doc_changed(self, doc):
        if doc is None or getattr(doc, 'image', None) is None:
            return
        # A different document starts a new dialog-local undo session.
        if doc is not self.doc:
            self._curves_undo.clear()
            self._bind_undo_document(doc)
        self._invalidate_full_cache()
        self.doc = doc
        self._load_from_doc()
        self._refresh_curves_undo_button()
        QTimer.singleShot(0, self._fit_after_load)

    def _load_from_doc(self):
        self._invalidate_full_cache()
        img = self.doc.image
        if img is None:
            from setiastro.saspro.widgets.action_prompt import offer_open_image
            offer_open_image(self, self.tr("No image"))
            return
        self._synced_src = img
        arr = np.asarray(img)
        if arr.dtype.kind in "ui":
            arr = arr.astype(np.float32) / np.iinfo(arr.dtype).max
        elif arr.dtype.kind == "f":
            mx = float(arr.max()) if arr.size else 1.0
            arr = (arr / mx).astype(np.float32) if mx > 1.0 else arr.astype(np.float32, copy=False)
        else:
            arr = arr.astype(np.float32, copy=False)
        self._full_img     = arr
        self._preview_img  = _downsample_for_preview(arr, 1200)
        self._preview_orig = self._preview_img.copy()
        self._preview_proc = None
        max_hist_dim = 1400
        h, w = arr.shape[:2]
        if max(h,w) > max_hist_dim:
            step = max(1, int(np.ceil(max(h,w)/max_hist_dim)))
            self._hist_base = arr[::step,::step,...]
        else:
            self._hist_base = arr
        self.hist.set_reference_image(self._hist_base)
        self.hist.set_channel(self._current_mode())
        self._show_proc = True
        self._quick_preview()
        self._update_preview_pix(
            self._preview_proc if self._preview_proc is not None else self._preview_orig,
            preserve_view=False)
        self._build_preview_luma_cdf()
        self._build_preview_rgb_cdfs()

    def _adopt_committed_image(self, new_full):
        """Fast post-Apply refresh. Adopt the already-computed full-res result
        (new_full, float32 in 0..1) as the working image instead of re-reading
        it from the document and re-deriving everything. Skips the doc round-trip,
        the full-res normalize scan, and the full-res downsample."""
        self._full_img = new_full
        # The processed preview we were already showing is exactly the new image
        # previewed (identity curves after Apply), so reuse it and skip a fresh
        # full-res downsample. Fall back to a downsample only if it's missing or
        # the wrong size.
        h, w = new_full.shape[:2]
        exp_w = w if w <= 1200 else 1200
        prev = self._preview_proc
        if not (isinstance(prev, np.ndarray) and prev.ndim >= 2 and prev.shape[1] == exp_w):
            prev = _downsample_for_preview(new_full, 1200)
        self._preview_img  = prev
        self._preview_orig = prev.copy()
        self._preview_proc = None
        max_hist_dim = 1400
        if max(h, w) > max_hist_dim:
            step = max(1, int(np.ceil(max(h, w) / max_hist_dim)))
            self._hist_base = new_full[::step, ::step, ...]
        else:
            self._hist_base = new_full
        self.hist.set_reference_image(self._hist_base)
        self.hist.set_channel(self._current_mode())
        self._show_proc = True
        self._build_preview_luma_cdf()
        self._build_preview_rgb_cdfs()

    def _build_lut01(self):
        f = getattr(self.editor, "getCurveFunction", lambda: None)()
        return build_curve_lut(f, size=65536) if f is not None else None

    def _toggle_preview(self, on):
        self._show_proc = bool(on)
        if self._preview_proc is None:
            self._quick_preview()
        img = self._preview_proc if (self._show_proc and self._preview_proc is not None) else self._preview_orig
        self._update_preview_pix(img)
        try:
            if not on:
                self.hist.set_result(clear_result=True)
            else:
                # Turning it off cleared the curve overlay; put the active
                # channel's curve back (None for a straight line).
                lut = self._build_all_active_luts().get(self._current_mode_key)
                self.hist.set_result(result_image=self._preview_proc, lut=lut,
                                     clear_result=lut is None)
        except Exception:
            pass
        self._set_status(self.tr("Preview ON") if self._show_proc else self.tr("Preview OFF"))

    def _quick_preview(self):
        if self._preview_img is None:
            return
        luts = self._build_all_active_luts()
        proc = self._apply_all_curves_once(self._preview_img, luts)
        proc = self._blend_with_mask(proc)
        self._preview_proc = proc
        # Full-frame precomputation is opt-in, not part of the preview.
        if self._full_bg_enabled:
            self._schedule_full_bg(luts)
        if self._show_proc:
            self._update_preview_pix(self._preview_proc)
        try:
            hist_proc = self._apply_all_curves_once(self._hist_base, luts)
            # result_image rather than a LUT: the composite spans several
            # per-channel LUTs plus Lab/HSV round-trips, so there is no single
            # monotone LUT to push the histogram through. The active channel's
            # LUT still drives the curve overlay. A straight-line curve has no
            # LUT (_build_all_active_luts skips identities), so clear the
            # overlay then; lut=None alone keeps the last one, which left the
            # applied curve drawn after Apply reset the curves.
            active_lut = luts.get(self._current_mode_key)
            self.hist.set_result(result_image=hist_proc, lut=active_lut,
                                 clear_result=active_lut is None)
        except Exception:
            pass
        try:
            bt, wt = self.editor.current_black_white_thresholds()
            if self._preview_img is not None and self._preview_img.ndim == 3 and self._preview_img.shape[2] >= 3:
                rgb = self._clip_counts_rgb_from_thresholds(bt, wt)
                def _fmt(pair):
                    cnt_b,cnt_w,fb,fw = pair
                    return self.tr("Bk {0:,} ({1:.2f}%)  Wt {2:,} ({3:.2f}%)").format(cnt_b,fb*100,cnt_w,fw*100)
                self._set_status(self.tr("Clipping —  R: {0}   G: {1}   B: {2}").format(
                    _fmt(rgb['r']), _fmt(rgb['g']), _fmt(rgb['b'])))
            else:
                below,above,f_below,f_above = self._clip_counts_from_thresholds(bt,wt)
                self._set_status(self.tr("Clipping —  Bk {0:,} ({1:.2f}%)   Wt {2:,} ({3:.2f}%)").format(
                    below,f_below*100,above,f_above*100))
        except Exception:
            pass

    def _flush_active_into_store(self):
        """Push the live editor's active-channel points into _curves_store so
        the signature and the built LUTs reflect the very latest edit."""
        try:
            self._curves_store[self._current_mode_key] = self._editor_points_norm()
        except Exception:
            pass

    def _full_result_signature(self):
        """A cheap, exact key for the current full-res output: every channel's
        control points (rounded) plus the active mask id. Same signature ->
        identical output, so a cached result under it is safe to commit."""
        try:
            store_sig = tuple(sorted(
                (str(k), tuple((round(float(x), 6), round(float(y), 6))
                               for (x, y) in (pts or [])))
                for k, pts in self._curves_store.items()
            ))
        except Exception:
            store_sig = None
        return (id(self.doc), id(getattr(self.doc, 'image', None)),
                store_sig, getattr(self.doc, 'active_mask_id', None))

    def _invalidate_full_cache(self):
        self._full_cache = None
        self._full_cache_sig = None
        self.__dict__.pop('_last_preview', None)
        self._pending_sig = None
        self._pending_luts = None

    def _toggle_full_background(self, enabled):
        self._full_bg_enabled = bool(enabled)
        QSettings().setValue('curves/full_resolution_background', self._full_bg_enabled)
        if self._full_bg_enabled:
            self._schedule_full_bg()
        else:
            # Ignore results from an in-flight worker, without destroying its QThread.
            self._invalidate_full_cache()
        self._refresh_bg_status()

    def _schedule_full_bg(self, luts=None):
        """Warm the full-res cache in the background for the current state.
        No-op if already cached/in-flight for this signature. Coalesces churn:
        only one worker runs at a time; the latest request wins."""
        if (self._full_img is None or not self._full_bg_enabled
                or getattr(self, '_memory_released', False)):
            return
        self._flush_active_into_store()
        sig = self._full_result_signature()
        # already have the exact result cached
        if self._full_cache is not None and self._full_cache_sig == sig:
            self._pending_sig = None
            self._refresh_bg_status()
            return
        # already computing this exact signature (held until its finished slot)
        if (self._bg_worker is not None
                and self._bg_worker_sig == sig):
            self._refresh_bg_status()
            return
        self._pending_sig = sig
        self._pending_luts = luts if luts is not None else self._build_all_active_luts()
        self._maybe_start_pending()
        self._refresh_bg_status()

    def _maybe_start_pending(self):
        if self._pending_sig is None or self._full_img is None:
            return
        # One worker at a time, held until its OWN finished slot has run, not
        # merely until isRunning() goes False. isRunning() drops before the
        # queued finished is delivered (Windows defers posted events while mouse
        # input is pending), so a curve drag could start worker B in that gap;
        # A's finished then deleteLater()'d B mid-run: qFatal "QThread: Destroyed
        # while thread is still running", SASpro gone, crash log empty.
        if self._bg_worker is not None:
            return
        sig = self._pending_sig
        luts = self._pending_luts
        self._pending_sig = None
        self._pending_luts = None
        try:
            w = _CurvesWorker(self._full_img, luts, self)
        except Exception:
            self._bg_worker = None
            return
        self._bg_worker = w
        self._bg_worker_sig = sig
        w.done.connect(lambda out, sg=sig: self._on_full_bg_ready(out, sg))
        w.finished.connect(self._on_bg_finished)
        w.start()
        self._refresh_bg_status()

    def _on_bg_finished(self):
        # Drop completed worker references and Qt resources.
        worker = self._bg_worker
        if worker is not None and worker.isRunning():
            return      # not the worker that finished: never delete a running QThread
        self._bg_worker = None
        self._bg_worker_sig = None
        if worker is not None:
            worker.deleteLater()
        if not getattr(self, '_memory_released', False):
            self._maybe_start_pending()
            self._refresh_bg_status()

    def _on_full_bg_ready(self, out01, sig):
        # Only cache if the result still matches the current state; otherwise it
        # was superseded by a later edit while computing -> discard it.
        try:
            current = self._full_result_signature()
        except Exception:
            current = None
        if (not self._full_bg_enabled or getattr(self, '_memory_released', False)
                or current is None or sig != current):
            return
        try:
            blended = self._blend_with_mask(out01)
        except Exception:
            return
        self._full_cache = blended
        self._full_cache_sig = sig

    def _run_preview(self):
        # The manual Preview control now just warms the same background cache
        # through the safe (signature-checked) pipeline.
        if self._full_img is None:
            return
        if self._full_bg_enabled:
            self._schedule_full_bg()

    def _on_preview_ready(self, out01):
        self._last_preview = self._blend_with_mask(out01)
        self._set_status(self.tr("Full-res ready (not shown)."))

    def _clip_counts_from_thresholds(self, black_t, white_t):
        if self._cdf is None or getattr(self,"_cdf_total_preview",0) <= 0:
            return 0,0,0.0,0.0
        bins  = int(getattr(self,"_cdf_bins",1024))
        scale = float(getattr(self,"_clip_scale",1.0))
        total_full = int(getattr(self,"_cdf_total_full",self._cdf_total_preview)) or 1
        total_prev = self._cdf_total_preview

        def _idx(t):
            return max(0, min(bins-1, int(np.floor(np.clip(float(t),0,1)*(bins-1)))))

        below_prev = int(self._cdf[_idx(black_t)]) if black_t is not None else 0
        above_prev = int(total_prev - self._cdf[_idx(white_t)]) if white_t is not None else 0
        below_full = max(0, min(total_full, int(round(below_prev*scale))))
        above_full = max(0, min(total_full, int(round(above_prev*scale))))
        return below_full, above_full, below_full/float(total_full), above_full/float(total_full)

    def _clip_counts_rgb_from_thresholds(self, black_t, white_t):
        out = {"r":(0,0,0.0,0.0),"g":(0,0,0.0,0.0),"b":(0,0,0.0,0.0)}
        if getattr(self,"_cdf_rgb",None) is None:
            return out
        bins  = int(getattr(self,"_cdf_bins",1024))
        scale = float(getattr(self,"_clip_scale",1.0))
        total_full = int(getattr(self,"_cdf_total_full",self._cdf_rgb["total_preview"])) or 1
        total_prev = int(self._cdf_rgb["total_preview"]) or 1

        def _idx(t):
            return max(0, min(bins-1, int(np.floor(np.clip(float(t),0,1)*(bins-1)))))

        for ch in ("r","g","b"):
            cdf = self._cdf_rgb[ch]
            below_prev = int(cdf[_idx(black_t)]) if black_t is not None else 0
            above_prev = int(total_prev - cdf[_idx(white_t)]) if white_t is not None else 0
            below_full = max(0, min(total_full, int(round(below_prev*scale))))
            above_full = max(0, min(total_full, int(round(above_prev*scale))))
            out[ch] = (below_full, above_full, below_full/float(total_full), above_full/float(total_full))
        return out

    def _curves_params(self) -> dict:
        """
        Canonical multi-curve preset for the drag handle — identical in shape to
        what _save_current_as_preset persists and what apply_curves_via_preset
        consumes (kind="curves_multi", modes keyed by K/R/G/B/L*/a*/b*/Chroma/
        Saturation, points normalized 0..1).

        CRITICAL: flush the active channel's live editor state into the store
        first, exactly as _save_current_as_preset / export_preview_ops do —
        otherwise mid-edit adjustments on the current channel are lost.
        """
        try:
            self._curves_store[self._current_mode_key] = self._editor_points_norm()
        except Exception:
            pass

        modes = {}
        for k, pts in self._curves_store.items():
            if not isinstance(pts, (list, tuple)) or len(pts) < 2:
                continue
            modes[k] = [(float(x), float(y)) for (x, y) in pts]

        return {
            "command_id": "curves",
            "kind": "curves_multi",
            "version": 2,
            "active": str(self._current_mode_key or "K"),
            "modes": modes,
        }

    def export_preview_ops(self):
        try:
            self._curves_store[self._current_mode_key] = self._editor_points_norm()
        except Exception:
            pass
        def _is_linear(pts):
            return isinstance(pts,(list,tuple)) and len(pts)==2 and pts[0]==(0.0,0.0) and pts[1]==(1.0,1.0)
        modes = {k:[(float(x),float(y)) for (x,y) in pts]
                 for k,pts in self._curves_store.items() if pts and not _is_linear(pts)}
        return {"version":1,"tool":"curves","modes":modes,"active":self._current_mode_key,
                "lut_size":65536,"mask":{"id":getattr(self.doc,"active_mask_id",None),
                                         "blend":"m*out+(1-m)*src"}}

    def _apply(self):
        # If the image was already committed/cleared, fall back to any cache.
        if self._full_img is None:
            cached = self._full_cache if self._full_cache is not None else \
                     getattr(self, "_last_preview", None)
            if cached is not None:
                self._commit(cached)
            return

        self._flush_active_into_store()
        sig = self._full_result_signature()

        # Instant path: the background already produced the exact current result.
        if self._full_cache is not None and self._full_cache_sig == sig:
            self._commit(self._full_cache)
            return

        # Not warm yet (applied faster than the worker finished, or a state the
        # background hasn't reached). Compute synchronously as a fallback.
        self._set_bg_status("")
        self._set_status(self.tr("Applying at full resolution\u2026"))
        try:
            self.lbl_status.repaint()   # paint the message before we block
        except Exception:
            pass
        luts  = self._build_all_active_luts()
        out01 = self._apply_all_curves_once(self._full_img, luts)
        out01 = self._blend_with_mask(out01)
        self._commit(out01)

    def _commit(self, out01):
        try:
            _marr,mid,mname = self._active_mask_layer()
            meta = {"step_name":"Curves","curves":{"mode":self._current_mode()},
                    "masked":bool(mid),"mask_id":mid,"mask_name":mname,
                    "mask_blend":"m*out + (1-m)*src"}
            try:
                self._remember_as_last_action()
            except Exception:
                pass
            mw = self._find_main_window()
            if mw is not None:
                last = getattr(mw,"_last_headless_command",None) or {}
                if last.get("command_id") == "curves":
                    meta["command_id"] = "curves"
                    meta["preset"] = dict(last.get("preset") or {})
            # apply_edit snapshots the old state; adopt the new buffer directly.
            # A view of the current image must still be copied before adoption.
            committed = (out01.copy() if np.shares_memory(out01, self.doc.image)
                         else out01)
            # A non-Curves edit (or an external Undo) breaks the local chain.
            if self._curves_undo and not self._refresh_curves_undo_button():
                self._curves_undo.clear()
            prior_undo_len = len(getattr(self.doc, '_undo', ()))
            try:    # the curves this commit applied, for the process console
                _desc_modes = dict(self._curves_params().get("modes", {}))
            except Exception:
                _desc_modes = None
            self._own_doc_edit = True
            try:
                self.doc.apply_edit(committed, metadata=meta, step_name='Curves')
            finally:
                self._own_doc_edit = False
            if _desc_modes is not None:
                describe_curves(_desc_modes,
                                np.ndim(committed) == 2 or (np.ndim(committed) == 3
                                                            and committed.shape[2] == 1),
                                mname if mid else None)
            self._synced_src = self.doc.image
            # Reuse the disk-backed document Undo snapshot; retain no image copy.
            stack = getattr(self.doc, '_undo', ())
            if len(stack) == prior_undo_len + 1 and stack[-1][2] == 'Curves':
                self._curves_undo.append((stack[-1][0], id(self.doc.image)))
            else:
                self._curves_undo.clear()
            try:
                self._remember_as_last_action()
            except Exception:
                pass
            self.__dict__.pop("_last_preview", None)
            # Drop precomputed results before refreshing the preview.
            self._invalidate_full_cache()
            self._status_bg = ""
            # adopt the result we already computed; no doc round-trip / reload
            self._adopt_committed_image(self.doc.image)
            if hasattr(self.editor, "clearSymmetryLine"):
                self.editor.clearSymmetryLine()
            self.editor.initCurve()
            for k in list(self._curves_store.keys()):
                self._curves_store[k] = [(0.0,0.0),(1.0,1.0)]
            self._refresh_overlays()
            self._quick_preview()
            self._refresh_curves_undo_button()
            self._set_status(self.tr("Applied. Image reloaded. All curves reset — keep tweaking."))
        except Exception as e:
            QMessageBox.critical(self, self.tr("Apply failed"), str(e))

    def _current_mode(self):
        for b in self.mode_group.buttons():
            if b.isChecked():
                return b.text()
        return "K (Brightness)"

    def _set_status(self, s):
        self._status_base = s or ""
        self._render_status()

    def _set_bg_status(self, s):
        """Live indicator for background/full-res work, shown next to the
        main status without clobbering it."""
        self._status_bg = s or ""
        self._render_status()

    def _render_status(self):
        base = getattr(self, "_status_base", "") or ""
        bg   = getattr(self, "_status_bg", "") or ""
        if base and bg:
            self.lbl_status.setText(f"{base}    \u2022    {bg}")
        else:
            self.lbl_status.setText(bg or base)

    def _refresh_bg_status(self):
        """Set the background indicator from current state: calculating while
        a worker runs or a job is pending, 'ready' once the cache matches the
        live curve, otherwise blank."""
        try:
            running = (self._bg_worker is not None and self._bg_worker.isRunning())
        except Exception:
            running = False
        if running or self._pending_sig is not None:
            self._set_bg_status(self.tr("Full resolution calculating in background\u2026"))
            return
        try:
            fresh = (self._full_cache is not None
                     and self._full_cache_sig == self._full_result_signature())
        except Exception:
            fresh = False
        self._set_bg_status(self.tr("Full resolution ready") if fresh else "")

    def _update_preview_pix(self, img01, preserve_view=True):
        if img01 is None:
            self.label.clear(); self._pix = None; return
        state = self._capture_view() if preserve_view else None
        qimg  = _float_to_qimage_rgb8(img01)
        pm    = QPixmap.fromImage(qimg)
        self._pix = pm
        if preserve_view and state is not None:
            fx,fy,zoom = state
            self._restore_view(fx,fy,zoom)
        else:
            self._apply_zoom()
            if not self._did_initial_fit:
                QTimer.singleShot(0, self._fit_once)

    def _active_mask_layer(self):
        mid = getattr(self.doc,"active_mask_id",None)
        if not mid: return None,None,None
        layer = getattr(self.doc,"masks",{}).get(mid)
        if layer is None: return None,None,None
        m = np.asarray(getattr(layer,"data",None))
        if m is None or m.size == 0: return None,None,None
        m = m.astype(np.float32, copy=False)
        if m.dtype.kind in "ui":
            m /= float(np.iinfo(m.dtype).max)
        else:
            mx = float(m.max()) if m.size else 1.0
            if mx > 1.0: m /= mx
        return np.clip(m,0.0,1.0), mid, getattr(layer,"name","Mask")

    def _resample_mask_if_needed(self, mask, out_hw):
        mh,mw = mask.shape[:2]; th,tw = out_hw
        if (mh,mw)==(th,tw): return mask
        yi = np.linspace(0,mh-1,th).astype(np.int32)
        xi = np.linspace(0,mw-1,tw).astype(np.int32)
        return mask[yi][:,xi]

    def _blend_with_mask(self, processed):
        mask,_mid,_mname = self._active_mask_layer()
        if mask is None: return processed
        out = processed.astype(np.float32, copy=False)
        src = self._full_img if (hasattr(self,"_full_img") and self._full_img is not None
                                 and out.shape[:2]==self._full_img.shape[:2]) else self._preview_img
        m = self._resample_mask_if_needed(mask, out.shape[:2])
        if out.ndim == 3 and out.shape[2] == 3: m = m[...,None]
        if src.ndim == 2 and out.ndim == 3: src = np.stack([src]*3, axis=-1)
        elif src.ndim == 3 and out.ndim == 2: src = src[...,0]
        return (m*out + (1.0-m)*src).astype(np.float32, copy=False)

    def closeEvent(self, ev):
        self._close_teardown()
        super().closeEvent(ev)

    def done(self, r):
        # Esc / Discard end a QDialog through done(), which never delivers
        # closeEvent: without this they ran only _cleanup_connections (via
        # finished), skipping the geometry save, the pop-out teardown and the
        # release, so the dialog kept its image until collected. Runs once.
        self._close_teardown()
        super().done(r)

    def _close_teardown(self):
        if getattr(self, "_close_torn_down", False):
            return
        self._close_torn_down = True
        try: self._save_window_geometry()
        except Exception: pass
        # If detached, remember the pop-out geometry (and leave the "active"
        # flag set so it reopens detached) but don't let its close signal try
        # to re-dock into a dialog that's being destroyed.
        try:
            win = getattr(self, "_popout_win", None)
            if win is not None:
                try: win.closed.disconnect(self._pop_in_panel)
                except Exception: pass
                self._save_popout_geometry(win)
                # Re-dock / tear down the detached panel before we drop buffers.
                try:
                    self._pop_in_panel()
                except Exception:
                    try:
                        win.hide()
                        win.deleteLater()
                    except Exception:
                        pass
                    self._popout_win = None
        except Exception: pass
        self._cleanup_connections()
        self._bind_undo_document(None)
        self._curves_undo.clear()
        try:
            self._release_memory()
        except Exception:
            pass

    def _release_memory(self):
        """Drop full/preview image buffers and pixmap so RAM can be reclaimed."""
        if getattr(self, "_memory_released", False):
            return
        self._memory_released = True

        self._invalidate_full_cache()
        self._synced_src = None
        self._full_img = None
        self._preview_img = None
        self._preview_orig = None
        self._preview_proc = None
        self._last_preview = None
        self._hist_base = None
        self._pix = None
        self._cdf = None
        self._cdf_rgb = None
        self.doc = None
        self._main = None
        try:
            self.label.clear()
        except Exception:
            pass
        try:
            self.hist.set_reference_image(None)
            self.hist.set_result(clear_result=True)
        except Exception:
            pass

        try:
            from setiastro.saspro.free_torch_memory import trim_process_memory
            trim_process_memory()
        except Exception:
            pass

    def _cleanup_connections(self):
        try:
            if self._follow_conn and hasattr(self._main,"currentDocumentChanged"):
                self._main.currentDocumentChanged.disconnect(self._on_active_doc_changed)
        except Exception:
            pass
        self._follow_conn = False
        try:
            thr = getattr(self,"_thr",None)
            if thr is not None:
                for fn in (thr.requestInterruption, thr.quit, lambda: thr.wait(250)):
                    try: fn()
                    except Exception: pass
        except Exception:
            pass
        try: self._thr = None
        except Exception: pass
        # stop the background full-res worker and cancel any pending job
        try:
            self._pending_sig = None
            self._pending_luts = None
            w = getattr(self, "_bg_worker", None)
            if w is not None:
                try: w.done.disconnect()
                except Exception: pass
                try: w.finished.disconnect()
                except Exception: pass
                if w.isRunning():
                    w.wait(3000)
            self._bg_worker = None
        except Exception:
            pass

    def _apply_zoom(self):
        if self._pix is None: return
        scaled = self._pix.scaled(self._pix.size()*self._zoom,
                                   Qt.AspectRatioMode.KeepAspectRatio,
                                   Qt.TransformationMode.SmoothTransformation)
        self.label.setPixmap(scaled)
        self.label.resize(scaled.size())

    def _set_zoom(self, z):
        self._zoom = float(max(0.05, min(z, 8.0)))
        self._apply_zoom()

    def _fit(self):
        if self._pix is None: return
        vp = self.scroll.viewport().size()
        if self._pix.width()==0 or self._pix.height()==0: return
        s = min(vp.width()/self._pix.width(), vp.height()/self._pix.height())
        self._set_zoom(max(0.05, s))

    def eventFilter(self, obj, ev):
        if obj is self.scroll.viewport():
            if ev.type() == QEvent.Type.Wheel:
                dy = ev.pixelDelta().y()
                if dy != 0:
                    abs_dy = abs(dy)
                    ctrl = bool(ev.modifiers() & Qt.KeyboardModifier.ControlModifier)
                    base = 1.012 if abs_dy<=3 else (1.025 if abs_dy<=10 else 1.040)
                    if ctrl: base += 0.015
                    factor = base if dy>0 else 1.0/base
                else:
                    dy = ev.angleDelta().y()
                    if dy == 0: ev.accept(); return True
                    ctrl = bool(ev.modifiers() & Qt.KeyboardModifier.ControlModifier)
                    step = 1.25 if ctrl else 1.15
                    factor = step if dy>0 else 1.0/step
                self._set_zoom(self._zoom*factor)
                ev.accept(); return True

            if ev.type()==QEvent.Type.MouseButtonPress and ev.button()==Qt.MouseButton.LeftButton:
                self._panning=True; self._pan_start=ev.position()
                self.scroll.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
                ev.accept(); return True
            if ev.type()==QEvent.Type.MouseMove and self._panning:
                d = ev.position()-self._pan_start
                h=self.scroll.horizontalScrollBar(); v=self.scroll.verticalScrollBar()
                h.setValue(h.value()-int(d.x())); v.setValue(v.value()-int(d.y()))
                self._pan_start=ev.position(); ev.accept(); return True
            if ev.type()==QEvent.Type.MouseButtonRelease and ev.button()==Qt.MouseButton.LeftButton:
                self._panning=False
                self.scroll.viewport().setCursor(Qt.CursorShape.ArrowCursor)
                ev.accept(); return True

            if ev.type()==QEvent.Type.MouseMove and not self._panning:
                lp = self.label.mapFrom(self.scroll.viewport(),
                                        QPoint(int(ev.position().x()), int(ev.position().y())))
                if 0<=lp.x()<self.label.width() and 0<=lp.y()<self.label.height():
                    self._on_preview_mouse_moved(lp.x(), lp.y())
                else:
                    self.editor.clearValueLines(); self.hist.clearValueLines()
                    self._set_status("")
                return False

            if ev.type()==QEvent.Type.MouseButtonDblClick and ev.button()==Qt.MouseButton.LeftButton:
                if self._preview_img is None or self._pix is None:
                    return False
                pos = self.label.mapFrom(self.scroll.viewport(), ev.pos())
                ix  = int(pos.x() / max(self._zoom, 1e-6))
                iy  = int(pos.y() / max(self._zoom, 1e-6))
                ix  = max(0, min(self._pix.width()-1,  ix))
                iy  = max(0, min(self._pix.height()-1, iy))
                img = self._preview_img
                rgb = self._pixel_rgb(img, ix, iy)
                if rgb is None:
                    return True
                # Pivot on the ACTIVE channel's axis, not on brightness.
                k = self._axis_value_from_rgb(*rgb)
                self.editor.setSymmetryPoint(k*360.0, 0.0)
                self._on_symmetry_pick(k, k)
                ev.accept(); return True

        if obj is self.label and ev.type()==QEvent.Type.Leave:
            self.editor.clearValueLines(); self.hist.clearValueLines()
            self._set_status(""); return False

        if obj is self.label and ev.type()==QEvent.Type.MouseButtonDblClick:
            if ev.button() != Qt.MouseButton.LeftButton:
                return False
            pos    = ev.position()
            mapped = self._map_label_xy_to_image_ij(pos.x(), pos.y())
            if not mapped or self._preview_img is None:
                return False
            ix,iy  = mapped
            img    = self._preview_img
            rgb    = self._pixel_rgb(img, ix, iy)
            if rgb is None: return True
            # Place the point on the ACTIVE channel's axis. On a*/b*/Chroma/
            # Saturation this is a Lab or HSV component, not brightness —
            # using brightness here dropped handles at unrelated positions,
            # and on a*/b* (where only the middle of the grid is reachable)
            # usually in dead space where no pixel ever lands.
            self._add_curve_point_at(self._axis_value_from_rgb(*rgb))
            ev.accept(); return True

        return super().eventFilter(obj, ev)

    def _on_hist_level_picked(self, u: float):
        """Double-click / Ctrl+click on the histogram: add a curve point at that
        level, as double-clicking the preview does. The histogram's x-axis is
        tone, which is the curve's axis only for K/R/G/B."""
        if self._current_mode_key in self._COLOUR_AXIS_KEYS:
            self._set_status(self.tr(
                "The histogram shows brightness, not {0}: double-click the preview to "
                "add a point at a pixel's {0}.").format(self._current_mode_key))
            return
        self._add_curve_point_at(float(u))

    def _add_curve_point_at(self, v: float):
        """Add a control point at input level v (0..1) on the active curve,
        on the curve as it is now (so the shape doesn't change)."""
        x = max(0.001, min(359.999, v*360.0))
        y = None
        try:
            f = self.editor.getCurveFunction()
            if f is not None: y = float(f(x))
        except Exception:
            pass
        if y is None: y = 360.0-x
        xs = [p.scenePos().x() for p in (self.editor.end_points+self.editor.control_points)]
        if any(abs(x-ex)<1e-3 for ex in xs):
            step = 0.002
            for ki in range(1,2000):
                for cand in (x+ki*step, x-ki*step):
                    if 0.001<cand<359.999 and all(abs(cand-ex)>=1e-3 for ex in xs):
                        x=cand; break
                else:
                    continue
                break
        self.editor.addControlPoint(x, y)
        self._set_status(self.tr("Added point at {0} = {1:.3f}").format(
            self._current_mode_key, v))

    def _reset_curve(self):
        restore_controls(self._factory)        # channel selection back to K
        self.chk_full_bg.setChecked(False)     # opt-in precompute: factory is off
        self.editor.initCurve()
        for k in list(self._curves_store.keys()):
            self._curves_store[k] = [(0.0,0.0),(1.0,1.0)]
        self._refresh_overlays()
        self._quick_preview()
        try:
            self.hist.set_result(clear_result=True)
        except Exception:
            pass
        self._set_status(self.tr("All curves reset."))

    def _find_main_window(self):
        p = self.parent()
        while p is not None and not hasattr(p, "docman"):
            p = p.parent()
        return p

    def _apply_preset_dict(self, preset):
        preset = preset or {}
        if preset.get("kind")=="curves_multi" or ("modes" in preset and isinstance(preset.get("modes"),dict)):
            modes = preset.get("modes",{}) or {}
            active = str(preset.get("active") or "K")
            if active not in self._curves_store: active = "K"
            # Switch channel BEFORE filling the store: _on_mode_toggled stashes
            # the editor's points into the outgoing channel's slot, which would
            # otherwise overwrite one of the preset's curves.
            key_to_label = {v:k for k,v in self._mode_key_map.items()}
            want_label = key_to_label.get(active,"K (Brightness)")
            for b in self.mode_group.buttons():
                if b.text()==want_label:
                    b.setChecked(True); break
            self._current_mode_key = active
            for k in self._curves_store.keys():
                pts = modes.get(k)
                if isinstance(pts,(list,tuple)) and len(pts)>=2:
                    self._curves_store[k] = [(float(x),float(y)) for (x,y) in pts]
                else:
                    self._curves_store[k] = [(0.0,0.0),(1.0,1.0)]
            self._editor_set_from_norm(self._curves_store[active])
            self._refresh_overlays(); self._quick_preview()
            self._set_status(self.tr("Preset: {0}  [multi]").format(preset.get("name",self.tr("(built-in)"))))
            return

        want = _norm_mode(preset.get("mode"))
        for b in self.mode_group.buttons():
            if b.text().lower()==want.lower():
                b.setChecked(True); break
        ptsN  = preset.get("points_norm")
        shape = preset.get("shape")
        amount = float(preset.get("amount",1.0))
        if not (isinstance(ptsN,(list,tuple)) and len(ptsN)>=2):
            try: ptsN = _shape_points_norm(str(shape or "linear"), amount)
            except Exception: ptsN = [(0.0,0.0),(1.0,1.0)]
        self._editor_set_from_norm(ptsN)
        self._curves_store[self._current_mode_key] = self._editor_points_norm()
        self._refresh_overlays(); self._quick_preview()
        shape_tag = f"[{shape}]" if shape else self.tr("[custom]")
        self._set_status(self.tr("Preset: {0}  {1}").format(
            preset.get("name",self.tr("(built-in)")), shape_tag))


_CURVE_PLANES = {
    "K": "K, same curve on R, G, B", "R": "R", "G": "G", "B": "B",
    "L*": "L* (Lab), on L*/100", "a*": "a* (Lab), on (a* + 128)/255", "b*": "b* (Lab), on (b* + 128)/255",
    "Chroma": "Chroma, on C/200 with C = √(a*² + b*²); a*, b* scaled by C'/C",
    "Saturation": "Saturation (HSV S)",
}


def describe_curves(modes: dict, is_mono: bool, mask_name: str | None = None) -> None:
    """Process-console lines for one Curves Apply (never called from a preview).
    `modes` maps K/R/G/B/L*/a*/b*/Chroma/Saturation to normalized (x, y) points;
    straight-line (identity) curves are skipped, as the apply skips them."""
    try:
        from setiastro.saspro.process_console import detail

        def _ident(pts):
            return (len(pts) == 2 and tuple(map(float, pts[0])) == (0.0, 0.0)
                    and tuple(map(float, pts[1])) == (1.0, 1.0))

        order = ("K", "R", "G", "B", "L*", "a*", "b*", "Chroma", "Saturation")
        active = [(k, modes[k]) for k in order
                  if k in modes and modes[k] and len(modes[k]) >= 2 and not _ident(modes[k])]
        if is_mono:   # only K and L* apply to a mono image
            active = [(k, p) for k, p in active if k in ("K", "L*")]
        if not active:
            detail("all curves are straight lines: nothing to apply")
            return
        lines = ["x' = LUT(x): monotone cubic (PCHIP) through the points, 65,536 entries, index ⌊x·65535⌋"]
        if not is_mono and len(active) > 1:
            lines.append("order: K, then R/G/B (composed with K), then L*/a*/b*/Chroma in Lab, then Saturation")
        for k, pts in active:
            plane = "K, mono plane" if (is_mono and k == "K") else _CURVE_PLANES.get(k, k)
            pp = "  ".join(f"({float(x):.3f}, {float(y):.3f})" for x, y in pts)
            lines.append(f"{plane}: {len(pts)} points  {pp}")
        if mask_name:
            lines.append(f"mask '{mask_name}': out = m·x' + (1 − m)·x")
        detail(*lines)
    except Exception:
        pass


# ── Headless apply (unchanged) ────────────────────────────────────────────────

def apply_curves_ops(doc, op: dict):
    try:
        if op.get("tool") != "curves":
            return False
        lut_size = int(op.get("lut_size", 65536))
        modes    = dict(op.get("modes", {}))
        if not modes:
            return True

        def _lut01_from_ptsN(ptsN, size=65536):
            pts_scene = _points_norm_to_scene(ptsN)
            if len(pts_scene) < 2:
                return np.linspace(0.0, 1.0, size, dtype=np.float32)
            xs = np.array([p[0] for p in pts_scene], dtype=np.float64)
            ys = np.array([p[1] for p in pts_scene], dtype=np.float64)
            if np.any(np.diff(xs) <= 0):
                xs += np.linspace(0, 1e-3, len(xs), dtype=np.float64)
            ys = 360.0 - ys
            inp = np.linspace(0.0, 360.0, size, dtype=np.float64)
            try:
                out = PchipInterpolator(xs, ys, extrapolate=True)(inp)
            except Exception:
                out = np.interp(inp, xs, ys)
            return np.clip(out/360.0, 0.0, 1.0).astype(np.float32)

        luts = {k: _lut01_from_ptsN(pts, lut_size) for k,pts in modes.items()}

        img = np.asarray(doc.image)
        if img.dtype.kind in "ui":
            img01 = img.astype(np.float32) / np.iinfo(img.dtype).max
        elif img.dtype.kind == "f":
            mx = float(img.max()) if img.size else 1.0
            img01 = (img / (mx if mx > 1.0 else 1.0)).astype(np.float32)
        else:
            img01 = img.astype(np.float32)

        out01 = CurvesDialogPro._apply_all_curves_once(None, img01, luts)

        dlg_like = CurvesDialogPro.__new__(CurvesDialogPro)
        dlg_like.doc = doc
        dlg_like._full_img = img01
        out01 = CurvesDialogPro._blend_with_mask(dlg_like, out01)

        meta = {"step_name":"Curves (Replay)",
                "curves":{"modes":list(modes.keys()),"lut_size":lut_size},
                "masked":bool(op.get("mask",{}).get("id")),
                "mask_id":op.get("mask",{}).get("id")}
        doc.apply_edit(out01.copy(), metadata=meta, step_name="Curves (Replay)")
        mid = getattr(doc, "active_mask_id", None)        # the mask _blend_with_mask used
        layer = (getattr(doc, "masks", {}) or {}).get(mid) if mid else None
        describe_curves(modes, out01.ndim == 2 or (out01.ndim == 3 and out01.shape[2] == 1),
                        (getattr(layer, "name", None) or "mask") if layer is not None else None)
        return True
    except Exception as e:
        print("apply_curves_ops failed:", e)
        return False


def _apply_mode_any(img01: np.ndarray, mode: str, lut01: np.ndarray) -> np.ndarray:
    if img01.ndim == 2 or (img01.ndim == 3 and img01.shape[2] == 1):
        ch = img01 if img01.ndim == 2 else img01[...,0]
        if _HAS_NUMBA:
            out = ch.copy(); _nb_apply_lut_mono_inplace(out, lut01)
        else:
            out = _np_apply_lut_channel(ch, lut01)
        return out

    m = mode.lower()
    if m == "k (brightness)":
        if _HAS_NUMBA:
            out = img01.copy(); _nb_apply_lut_color_inplace(out, lut01); return out
        return _np_apply_lut_rgb(img01, lut01)

    if m in ("r","g","b"):
        out = img01.copy(); idx = {"r":0,"g":1,"b":2}[m]
        if _HAS_NUMBA: _nb_apply_lut_mono_inplace(out[...,idx], lut01)
        else: out[...,idx] = _np_apply_lut_channel(out[...,idx], lut01)
        return out

    if m in ("l*","a*","b*","chroma"):
        if _HAS_NUMBA:
            xyz = rgb_to_xyz_numba(img01); lab = xyz_to_lab_numba(xyz)
        else:
            xyz = _np_rgb_to_xyz(img01); lab = _np_xyz_to_lab(xyz)
        if m == "l*":
            L = np.clip(lab[...,0]/100.0, 0.0, 1.0)
            if _HAS_NUMBA: _nb_apply_lut_mono_inplace(L, lut01)
            else: L = _np_apply_lut_channel(L, lut01)
            lab[...,0] = L*100.0
        elif m == "a*":
            a = lab[...,1]; an = np.clip((a+128.0)/255.0, 0.0, 1.0)
            if _HAS_NUMBA: _nb_apply_lut_mono_inplace(an, lut01)
            else: an = _np_apply_lut_channel(an, lut01)
            lab[...,1] = an*255.0-128.0
        elif m == "b*":
            b = lab[...,2]; bn = np.clip((b+128.0)/255.0, 0.0, 1.0)
            if _HAS_NUMBA: _nb_apply_lut_mono_inplace(bn, lut01)
            else: bn = _np_apply_lut_channel(bn, lut01)
            lab[...,2] = bn*255.0-128.0
        else:
            a = lab[...,1]; b = lab[...,2]; C = np.sqrt(a*a+b*b)
            Cn = np.clip(C/200.0, 0.0, 1.0)
            if _HAS_NUMBA: _nb_apply_lut_mono_inplace(Cn, lut01)
            else: Cn = _np_apply_lut_channel(Cn, lut01)
            ratio = np.divide(Cn*200.0, C, out=np.zeros_like(Cn), where=(C>0))
            lab[...,1] = a*ratio; lab[...,2] = b*ratio
        if _HAS_NUMBA:
            return np.clip(xyz_to_rgb_numba(lab_to_xyz_numba(lab)), 0.0, 1.0).astype(np.float32)
        return np.clip(_np_xyz_to_rgb(_np_lab_to_xyz(lab)), 0.0, 1.0).astype(np.float32)

    if m == "saturation":
        if _HAS_NUMBA: hsv = rgb_to_hsv_numba(img01)
        else: hsv = _np_rgb_to_hsv(img01)
        S = np.clip(hsv[...,1], 0.0, 1.0)
        if _HAS_NUMBA: _nb_apply_lut_mono_inplace(S, lut01)
        else: S = _np_apply_lut_channel(S, lut01)
        hsv[...,1] = np.clip(S, 0.0, 1.0)
        if _HAS_NUMBA: return np.clip(hsv_to_rgb_numba(hsv), 0.0, 1.0).astype(np.float32)
        return np.clip(_np_hsv_to_rgb(hsv), 0.0, 1.0).astype(np.float32)

    if _HAS_NUMBA:
        out = img01.copy(); _nb_apply_lut_color_inplace(out, lut01); return out
    return _np_apply_lut_rgb(img01, lut01)