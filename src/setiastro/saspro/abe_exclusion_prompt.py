# src/setiastro/saspro/abe_exclusion_prompt.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""
The stop an ADBE run over a View Bundle makes before each image (GiPa Fay's
request, 2026-12-14). It shows the image; exclusion areas are drawn on it with
the ADBE window's mouse (left-drag around a galaxy or nebula). The areas reach
the run as the preset's "exclusion_polygons", in image pixels, where
tool_cores/abe.exclusion_mask_for turns them into the mask the dialog's
polygons make.

Areas drawn on one image are offered again on the next image of the same size,
so a bundle of registered frames needs them drawn once. "Run All Remaining"
stops asking for the rest of the images of that size.

A Function Bundle with an ADBE step stops at that step, so the image shown is
the one ADBE gets: the steps before it (a crop, say) have already run. Each
ADBE step of a bundle keeps its own areas (BundleAreaStops).
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt6.QtGui import (
    QBrush, QColor, QCursor, QPainter, QPainterPath, QPen, QPixmap, QPolygonF, QTransform,
)
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QDialog, QGraphicsPathItem, QGraphicsPixmapItem,
    QGraphicsPolygonItem, QGraphicsScene, QGraphicsView, QHBoxLayout, QLabel,
    QPushButton, QVBoxLayout,
)

# Longest side of the copy that is shown. The areas stay in full-image pixels:
# the scene is the full image size and the shown copy is scaled up to fill it.
_DISPLAY_MAX = 2048

_FILL = QColor(0, 200, 0, 70)
_EDGE = QColor(0, 230, 0)


def payload_with_areas(payload: dict, polygons) -> dict:
    """A copy of an ADBE shortcut payload whose preset carries `polygons`
    (one [[x, y], ...] list per area, image pixels) as its exclusion areas.
    No polygons: the copy carries none."""
    pl = dict(payload or {})
    pre = dict(pl.get("preset") or {})
    if polygons:
        pre["exclusion_polygons"] = [[[int(round(x)), int(round(y))] for x, y in poly]
                                     for poly in polygons]
    else:
        pre.pop("exclusion_polygons", None)
    pl["preset"] = pre
    return pl


def is_headless_abe(payload) -> bool:
    """An ADBE preset run headless: not a grip that opens the ADBE window."""
    pl = payload if isinstance(payload, dict) else {}
    if pl.get("open_tool"):
        return False
    cid = pl.get("command_id")
    if not isinstance(cid, str):
        return False
    try:
        from setiastro.saspro.command_ids import normalize_command_id
        cid = normalize_command_id(cid)
    except Exception:
        cid = cid.strip().lower()
    return cid == "abe"


def _bundle_steps(payload):
    """A Function Bundle's runnable steps, or None for any other payload."""
    pl = payload if isinstance(payload, dict) else {}
    if pl.get("command_id") not in ("function_bundle", "bundle_functions"):
        return None
    return [s for s in (pl.get("steps") or []) if isinstance(s, dict) and s.get("command_id")]


def has_abe_stop(payload) -> bool:
    """True for a headless ADBE preset, or a Function Bundle with one as a step."""
    steps = _bundle_steps(payload)
    if steps is None:
        return is_headless_abe(payload)
    return any(is_headless_abe(s) for s in steps)


@contextmanager
def _no_override_cursor():
    """Take the app's busy cursors off while a stop is open (a Function Bundle
    run sets one, and it would sit on the drawing), then put them back."""
    taken = []
    try:
        while QApplication.overrideCursor() is not None and len(taken) < 32:
            taken.append(QCursor(QApplication.overrideCursor()))
            QApplication.restoreOverrideCursor()
    except Exception:
        pass
    try:
        yield
    finally:
        for cur in reversed(taken):
            try:
                QApplication.setOverrideCursor(cur)
            except Exception:
                pass


def _display_copy(image) -> np.ndarray:
    """Float [0, 1] copy of `image`, at most _DISPLAY_MAX on its longest side."""
    a = np.asarray(image)
    if a.dtype.kind in "ui":
        a = a.astype(np.float32) / float(np.iinfo(a.dtype).max)
    else:
        a = a.astype(np.float32, copy=False)
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[..., 0]
    elif a.ndim == 3 and a.shape[2] > 3:
        a = a[..., :3]
    H, W = a.shape[:2]
    longest = max(H, W)
    if longest > _DISPLAY_MAX:
        import cv2
        f = _DISPLAY_MAX / float(longest)
        size = (max(1, int(round(W * f))), max(1, int(round(H * f))))
        a = cv2.resize(np.ascontiguousarray(a), size, interpolation=cv2.INTER_AREA)
    return np.clip(np.nan_to_num(a, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)


class _AreaView(QGraphicsView):
    """The image with its areas. Left-drag draws an area, right-click removes the
    one under the cursor, the wheel zooms, middle-drag or Ctrl+left-drag pans:
    the ADBE window's mouse."""

    def __init__(self, owner, width: int, height: int):
        super().__init__(owner)
        self._owner = owner
        self._W, self._H = int(width), int(height)
        sc = QGraphicsScene(self)
        sc.setSceneRect(QRectF(0, 0, self._W, self._H))
        self.setScene(sc)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setBackgroundBrush(QColor(24, 24, 24))
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        self._pix_item: QGraphicsPixmapItem | None = None
        self.areas: list[QGraphicsPolygonItem] = []
        self._draft: list[QPointF] | None = None
        self._draft_item: QGraphicsPathItem | None = None
        self._pan_last = None
        self._user_zoomed = False
        self._pen = QPen(_EDGE)
        self._pen.setCosmetic(True)
        self._pen.setWidth(1)

    # -- content ------------------------------------------------------------
    def set_pixmap(self, pix: QPixmap):
        if self._pix_item is not None:
            self.scene().removeItem(self._pix_item)
        it = QGraphicsPixmapItem(pix)
        it.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        it.setTransform(QTransform.fromScale(self._W / max(1, pix.width()),
                                             self._H / max(1, pix.height())))
        it.setZValue(-1)
        self.scene().addItem(it)
        self._pix_item = it

    def add_area(self, points) -> bool:
        """Add one area from (x, y) image pixels; False when it has under 3
        distinct whole-pixel vertices (no area at all)."""
        pts = [QPointF(float(x), float(y)) for x, y in points]
        if len({(int(round(p.x())), int(round(p.y()))) for p in pts}) < 3:
            return False
        item = QGraphicsPolygonItem(QPolygonF(pts))
        item.setPen(self._pen)
        item.setBrush(QBrush(_FILL))
        self.scene().addItem(item)
        self.areas.append(item)
        return True

    def remove_area(self, item):
        if item in self.areas:
            self.areas.remove(item)
            self.scene().removeItem(item)

    def polygons(self) -> list:
        out = []
        for item in self.areas:
            poly = item.polygon()
            out.append([[poly.at(i).x(), poly.at(i).y()] for i in range(poly.count())])
        return out

    def fit(self):
        self._user_zoomed = False
        self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    # -- mouse ----------------------------------------------------------------
    def _clamped(self, pos) -> QPointF:
        # A drag past the edge follows the edge, so an area around a corner
        # takes the corner in (the ADBE window's clamp).
        p = self.mapToScene(pos.toPoint())
        return QPointF(min(max(p.x(), 0.0), self._W - 1.0),
                       min(max(p.y(), 0.0), self._H - 1.0))

    def _update_draft(self):
        if not self._draft:
            return
        path = QPainterPath(self._draft[0])
        for p in self._draft[1:]:
            path.lineTo(p)
        if self._draft_item is None:
            self._draft_item = QGraphicsPathItem()
            self._draft_item.setPen(self._pen)
            self.scene().addItem(self._draft_item)
        self._draft_item.setPath(path)

    def mousePressEvent(self, ev):
        b = ev.button()
        ctrl = bool(ev.modifiers() & Qt.KeyboardModifier.ControlModifier)
        if b == Qt.MouseButton.MiddleButton or (b == Qt.MouseButton.LeftButton and ctrl):
            self._pan_last = ev.position()
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
            ev.accept()
            return
        if b == Qt.MouseButton.LeftButton:
            self._draft = [self._clamped(ev.position())]
            self._update_draft()
            ev.accept()
            return
        if b == Qt.MouseButton.RightButton:
            sp = self.mapToScene(ev.position().toPoint())
            for item in reversed(self.areas):          # topmost first
                if item.contains(item.mapFromScene(sp)):
                    self.remove_area(item)
                    self._owner._areas_changed()
                    break
            ev.accept()
            return
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        if self._pan_last is not None:
            d = ev.position() - self._pan_last
            self._pan_last = ev.position()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - int(d.x()))
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - int(d.y()))
            ev.accept()
            return
        if self._draft is not None:
            p = self._clamped(ev.position())
            last = self._draft[-1]
            if abs(p.x() - last.x()) >= 0.5 or abs(p.y() - last.y()) >= 0.5:
                self._draft.append(p)
                self._update_draft()
            ev.accept()
            return
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev):
        if self._pan_last is not None and ev.button() in (Qt.MouseButton.MiddleButton,
                                                          Qt.MouseButton.LeftButton):
            self._pan_last = None
            self.viewport().unsetCursor()
            ev.accept()
            return
        if self._draft is not None and ev.button() == Qt.MouseButton.LeftButton:
            pts = [(p.x(), p.y()) for p in self._draft]
            self._draft = None
            if self._draft_item is not None:
                self.scene().removeItem(self._draft_item)
                self._draft_item = None
            if self.add_area(pts):
                self._owner._areas_changed()
            ev.accept()
            return
        super().mouseReleaseEvent(ev)

    def wheelEvent(self, ev):
        dy = ev.angleDelta().y() or ev.pixelDelta().y()
        if not dy:
            return
        factor = 1.15 ** (dy / 120.0)
        cur = self.transform().m11()
        fit_scale = min(self.viewport().width() / max(1, self._W),
                        self.viewport().height() / max(1, self._H))
        new = min(max(cur * factor, fit_scale * 0.5), 16.0)
        if cur > 0 and abs(new - cur) > 1e-9:
            self.scale(new / cur, new / cur)
            self._user_zoomed = True
        ev.accept()

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        if not self._user_zoomed:
            self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)


class ExclusionAreaPrompt(QDialog):
    """One image of an ADBE bundle run: draw areas, then Run, Run All Remaining,
    Skip This Image or Stop. `choice` holds the answer ("stop" for Esc or the
    close button: nothing more runs, which is the safe reading).

    step=(step_no, n_steps) marks a Function Bundle's ADBE step."""

    def __init__(self, parent, image, name: str, index: int, total: int, polygons=None,
                 step=None):
        super().__init__(parent)
        self.choice = "stop"
        self.setWindowTitle(self.tr("ADBE Exclusion Areas: {0} ({1} of {2})").format(
            name, index, total))
        self.setModal(True)
        H, W = (int(v) for v in np.asarray(image).shape[:2])
        self._small = _display_copy(image)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        tip = QLabel(self.tr(
            "Left-drag around a galaxy or nebula so ADBE doesn't sample there. "
            "Right-click an area to remove it. Scroll to zoom; middle-drag or "
            "Ctrl+drag to pan."))
        tip.setWordWrap(True)
        lay.addWidget(tip)

        step_no, n_steps = (int(step[0]), int(step[1])) if step else (0, 0)
        self.lbl_step = QLabel("")
        self.lbl_step.setWordWrap(True)
        if step_no > 1:
            self.lbl_step.setText(self.tr(
                "Function Bundle step {0} of {1}. The steps before it have already "
                "run on this image.").format(step_no, n_steps))
        elif step_no == 1:
            self.lbl_step.setText(self.tr("Function Bundle step {0} of {1}.").format(
                step_no, n_steps))
        self.lbl_step.setVisible(step_no > 0)
        lay.addWidget(self.lbl_step)

        self.lbl_carried = QLabel("")
        self.lbl_carried.setWordWrap(True)
        self.lbl_carried.setStyleSheet("color: #3a9d3a;")
        lay.addWidget(self.lbl_carried)

        self.view = _AreaView(self, W, H)
        lay.addWidget(self.view, 1)

        tools = QHBoxLayout()
        self.chk_stretch = QCheckBox(self.tr("Autostretch"))
        self.chk_stretch.setChecked(True)
        self.chk_stretch.setToolTip(self.tr("Display only; ADBE runs on the image as it is."))
        self.chk_stretch.toggled.connect(self._render)
        tools.addWidget(self.chk_stretch)
        self.btn_undo = QPushButton(self.tr("Undo Last Area"))
        self.btn_undo.clicked.connect(self._undo_last)
        tools.addWidget(self.btn_undo)
        self.btn_clear = QPushButton(self.tr("Clear Areas"))
        self.btn_clear.clicked.connect(self._clear)
        tools.addWidget(self.btn_clear)
        btn_fit = QPushButton(self.tr("Fit"))
        btn_fit.clicked.connect(self.view.fit)
        tools.addWidget(btn_fit)
        tools.addStretch(1)
        self.lbl_count = QLabel("")
        tools.addWidget(self.lbl_count)
        lay.addLayout(tools)

        row = QHBoxLayout()
        btn_stop = QPushButton(self.tr("Stop"))
        btn_stop.setToolTip(self.tr("Stops the run here. Images already done keep "
                                    "their ADBE; the rest are left untouched."))
        btn_stop.clicked.connect(lambda: self._answer("stop"))
        row.addWidget(btn_stop)
        row.addStretch(1)
        btn_skip = QPushButton(self.tr("Skip This Image"))
        if step_no > 1:
            btn_skip.setToolTip(self.tr(
                "Runs no more steps on this image and goes to the next one. A file is "
                "left unchanged; an open image keeps the steps that already ran."))
        else:
            btn_skip.setToolTip(self.tr("Leaves this image unchanged and goes to the next one."))
        btn_skip.clicked.connect(lambda: self._answer("skip"))
        row.addWidget(btn_skip)
        self.btn_all = QPushButton(self.tr("Run All Remaining"))
        self.btn_all.setToolTip(self.tr(
            "Runs this image and every remaining image of the same size with these "
            "areas, without stopping again."))
        self.btn_all.clicked.connect(lambda: self._answer("run_all"))
        self.btn_all.setVisible(index < total)
        row.addWidget(self.btn_all)
        self.btn_run = QPushButton(self.tr("Run"))
        self.btn_run.setToolTip(self.tr("Runs ADBE on this image with these areas. "
                                        "With no areas it samples the whole frame."))
        self.btn_run.clicked.connect(lambda: self._answer("run"))
        self.btn_run.setDefault(True)
        try:
            from setiastro.saspro.widgets.action_prompt import style_action_button
            style_action_button(self.btn_run, "recommended")
        except Exception:
            pass
        row.addWidget(self.btn_run)
        lay.addLayout(row)

        n_carried = 0
        for poly in (polygons or []):
            if self.view.add_area(poly):
                n_carried += 1
        if n_carried:
            self.lbl_carried.setText(self.tr(
                "The {0} area(s) from the previous image are drawn here. "
                "Change them, or press Run.").format(n_carried))
        self.lbl_carried.setVisible(bool(n_carried))

        self._render()
        self._areas_changed()

        scr = (parent.screen() if parent is not None else None) or QApplication.primaryScreen()
        if scr is not None:
            ag = scr.availableGeometry()
            self.resize(int(min(1280, ag.width() * 0.8)), int(min(940, ag.height() * 0.85)))
        else:
            self.resize(1100, 800)
        QTimer.singleShot(0, self.view.fit)

    def _render(self, *_):
        from setiastro.saspro.abe import _render_display_u8
        _buf, qimg = _render_display_u8(self._small, self.chk_stretch.isChecked())
        self.view.set_pixmap(QPixmap.fromImage(qimg))   # fromImage copies: _buf may go

    def _areas_changed(self):
        n = len(self.view.areas)
        self.lbl_count.setText(self.tr("{0} area(s)").format(n))
        self.btn_undo.setEnabled(n > 0)
        self.btn_clear.setEnabled(n > 0)

    def _undo_last(self):
        if self.view.areas:
            self.view.remove_area(self.view.areas[-1])
            self._areas_changed()

    def _clear(self):
        for item in list(self.view.areas):
            self.view.remove_area(item)
        self._areas_changed()

    def _answer(self, choice: str):
        self.choice = choice
        self.accept()

    def reject(self):
        self.choice = "stop"
        super().reject()

    def polygons(self) -> list:
        return self.view.polygons()


class AreaPauses:
    """The stops of one bundle run. Keeps the last areas and the image size they
    were drawn on, and whether "Run All Remaining" was pressed."""

    def __init__(self, parent, total: int):
        self._parent = parent
        self._total = max(1, int(total))
        self._polys: list = []
        self._hw = None
        self._run_all = False

    def ask(self, image, name: str, index: int, step=None):
        """("run", areas), ("skip", []) or ("stop", []) for one image."""
        hw = tuple(int(v) for v in np.asarray(image).shape[:2])
        same = hw == self._hw
        if self._run_all and same:
            return "run", list(self._polys)
        dlg = ExclusionAreaPrompt(self._parent, image, name, index, self._total,
                                  self._polys if same else None, step=step)
        try:
            with _no_override_cursor():
                dlg.exec()
            choice, polys = dlg.choice, dlg.polygons()
        finally:
            dlg.deleteLater()
        if choice in ("run", "run_all"):
            self._polys, self._hw = polys, hw
            if choice == "run_all":
                self._run_all = True
            return "run", polys
        return choice, []


class BundleAreaStops:
    """The ADBE stops of one bundle run: a plain ADBE preset, or a Function
    Bundle with ADBE steps. Each ADBE step keeps its own areas and its own
    "Run All Remaining", since a bundle running ADBE twice can want different
    areas for each pass."""

    def __init__(self, parent, total: int, payload):
        self._parent = parent
        self._total = max(1, int(total))
        steps = _bundle_steps(payload)
        self._n_steps = len(steps) if steps is not None else 0
        self._pauses: dict = {}

    @staticmethod
    def stops_at(step) -> bool:
        return is_headless_abe(step)

    def ask(self, step: dict, step_no: int, image, name: str, index: int):
        """Before `step` (step number step_no of a Function Bundle; 1 for a
        plain preset) runs on image number `index` of the run: ("run", the
        step to run), ("skip", None) or ("stop", None). A step that isn't
        ADBE, or an image that can't be shown, runs as it is."""
        if image is None or not is_headless_abe(step):
            return "run", step
        pauses = self._pauses.get(step_no)
        if pauses is None:
            pauses = self._pauses[step_no] = AreaPauses(self._parent, self._total)
        choice, polys = pauses.ask(image, name, index,
                                   step=(step_no, self._n_steps) if self._n_steps else None)
        if choice != "run":
            return choice, None
        return "run", payload_with_areas(step, polys)
