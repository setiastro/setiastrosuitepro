#saspro/backgroundneutral.py
from __future__ import annotations
import numpy as np

from PyQt6.QtCore import Qt, QPointF, QRectF, QEvent, QTimer, QCoreApplication
from PyQt6.QtGui import QImage, QPixmap, QPen, QColor, QIcon, QPainter
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QLabel, QGraphicsView, QGraphicsScene,
    QHBoxLayout, QPushButton, QMessageBox, QGraphicsRectItem
)

# Reuse existing helpers + autostretch
from setiastro.saspro.imageops.stretch import stretch_color_image
# Shared utilities
from setiastro.saspro.widgets.image_utils import extract_mask_from_document as _active_mask_array_from_doc
from setiastro.saspro.widgets.preview_zoom import PreviewZoomBar
from setiastro.saspro.widgets.image_utils import run_row_blocks, rgb_mean_f32
from setiastro.saspro.widgets.theme_colors import soft_text
from setiastro.saspro.widgets.guide_hint import point_at


def _tr(text: str) -> str:
    return QCoreApplication.translate("BackgroundNeutral", text)



# ----------------------------
# Core neutralization function
# ----------------------------
from setiastro.saspro.tool_cores.background_neutral import (   # noqa: E402  (the shared core, re-exported)
    _remove_channel_pedestal, background_neutralize_rgb, _PATCH_SEARCH_SEED,
    _find_best_patch_center, auto_rect_box, auto_rect_50x50,
)


from setiastro.saspro.console_lines import _describe_bn   # noqa: F401  (Qt-free, shared with the tool core)

# --------------------------------
# Headless apply (doc + preset in)
# --------------------------------
def apply_background_neutral_to_doc(doc, preset: dict | None = None):
    """
    Headless entrypoint (used by DnD shortcuts).
    Preset schema:
      {
        "mode": "auto" | "rect",
        # rect in normalized coords if mode == "rect"
        "rect_norm": [x0, y0, w, h]   # each in 0..1
      }
    Defaults to {"mode": "auto"}.
    """
    from setiastro.saspro.ops.tool_registry import ToolContext
    from setiastro.saspro.tool_cores.background_neutral import SPEC
    from setiastro.saspro.tool_cores._doc_mask import run_core_with_legacy_mask
    run_core_with_legacy_mask(SPEC, doc, dict(preset or {}), ToolContext(), scale_over_one=True)


# -------------------------
# Interactive BN dialog UI
# -------------------------
class BackgroundNeutralizationDialog(QDialog):
    def __init__(self, parent, doc, icon: QIcon | None = None):
        super().__init__(parent)
        self._main = parent
        self.doc = doc
        self._pending_preset = None  # stash for double-click-open seeding (survives reload/clear)

        self._connected_current_doc_changed = False
        if hasattr(self._main, "currentDocumentChanged"):
            try:
                self._main.currentDocumentChanged.connect(self._on_active_doc_changed)
                self._connected_current_doc_changed = True
            except Exception:
                self._connected_current_doc_changed = False

        self.finished.connect(self._cleanup_connections)
        try:
            self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        except Exception:
            pass  # older PyQt6 versions

        if icon:
            self.setWindowIcon(icon)
        self.setWindowTitle(self.tr("Background Neutralization"))
        self.resize(900, 600)

        self.setWindowFlag(Qt.WindowType.Window, True)
        import platform
        if platform.system() == "Darwin":
            self.setWindowFlag(Qt.WindowType.Tool, True)  
        # Non-modal: allow user to switch between images while dialog is open
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setModal(False)
        #self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)

        self.auto_stretch = True
        self.zoom_factor = 1.0
        self._user_zoomed = False
        self._pan_pos = None
        self._pan_button = Qt.MouseButton.NoButton

        # --- scene / view ---
        self.scene = QGraphicsScene(self)
        self.graphics_view = QGraphicsView(self)
        self.graphics_view.setScene(self.scene)
        self.graphics_view.setRenderHints(
            QPainter.RenderHint.Antialiasing |
            QPainter.RenderHint.SmoothPixmapTransform
        )
        self.graphics_view.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.graphics_view.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)

        # --- main layout ---
        layout = QVBoxLayout(self)
        instruction = QLabel(self.tr(
            "Left-click and drag on the preview below to draw a box over empty sky "
            "(no stars or nebula), or click Find Background to pick one automatically. "
            "Middle-drag or hold %1 while dragging to pan. Use the mouse wheel to zoom. "
            "Then click Apply Neutralization."
        ).replace("%1", "⌘" if platform.system() == "Darwin" else self.tr("Ctrl")))
        instruction.setWordWrap(True)
        soft_text(instruction)
        layout.addWidget(instruction)
        layout.addWidget(self.graphics_view, 1)

        # Buttons row
        btn_row = QHBoxLayout()
        self.btn_apply = QPushButton(self.tr("Apply Neutralization"))
        self.btn_cancel = QPushButton(self.tr("Cancel"))
        self.btn_toggle_stretch = QPushButton(self.tr("Toggle Auto-Stretch"))
        self.btn_find_bg = QPushButton(self.tr("Find Background"))
        btn_row.addWidget(self.btn_apply)
        btn_row.addWidget(self.btn_cancel)
        btn_row.addWidget(self.btn_toggle_stretch)
        btn_row.addWidget(self.btn_find_bg)
        layout.addLayout(btn_row)
        self.btn_apply.setToolTip(self.tr(
            "Make the sky inside the box neutral gray across the whole image, then close "
            "this window. Bright stars and highlights keep their color."))
        self.btn_toggle_stretch.setToolTip(self.tr(
            "Switch the preview between stretched (faint sky visible) and unstretched. "
            "Display only; Apply always works on the unstretched image."))
        self.btn_find_bg.setToolTip(self.tr(
            "Pick a 50 × 50 pixel patch of the darkest sky automatically and mark its "
            "center with a gold crosshair. Replaces any box you drew."))

        self.zoom_bar = PreviewZoomBar(
            self, self.graphics_view.viewport(), zoom_in=self.zoom_in,
            zoom_out=self.zoom_out, actual=self._zoom_actual,
            fit=self.fit_to_view,
            scale=lambda: self.graphics_view.transform().m11(),
            wheel_buttons=True, native_middle=True,
        )
        layout.insertWidget(2, self.zoom_bar)

        # --- preset drag handle (grip) ---
        try:
            from setiastro.saspro.shortcuts import PresetDragHandle
            from setiastro.saspro.help_support import make_help_button
            try:
                from setiastro.saspro.resources import neutral_path
                _grip_icon = QIcon(neutral_path)
            except Exception:
                _grip_icon = QIcon()
            drag_row = QHBoxLayout()
            drag_row.setContentsMargins(0, 0, 0, 0)
            self.preset_drag_handle = PresetDragHandle(
                "background_neutral", self.get_preset, icon=_grip_icon,
                tooltip=self.tr(
                    "Drag to the canvas to create a Background Neutralization "
                    "shortcut with these exact settings.\n"
                    "Drop directly on an image to apply them headlessly."
                ),
                parent=self,
            )
            drag_row.addWidget(self.preset_drag_handle)
            drag_row.addStretch(1)
            self.btn_help = make_help_button("background_neutral", self)
            drag_row.addWidget(self.btn_help)
            layout.addLayout(drag_row)
        except Exception:
            pass

        # Events
        self.btn_apply.clicked.connect(self._on_apply)
        self.btn_cancel.clicked.connect(self.close)
        self.btn_toggle_stretch.clicked.connect(self._toggle_auto_stretch)
        self.btn_find_bg.clicked.connect(self._on_find_background)


        self.graphics_view.viewport().installEventFilter(self)
        self.origin_scene = QPointF()
        self.current_rect_scene = QRectF()
        self.selection_item: QGraphicsRectItem | None = None
        self.drawing = False
        self._box_found = False     # True: the box came from Find Background

        self._load_image()

    # ---- active document change ------------------------------------
    def _on_active_doc_changed(self, doc):
        """Called when user clicks a different image window."""
        if doc is None or getattr(doc, "image", None) is None:
            return
        # A box drawn on one image means nothing on another: drop it, so
        # Apply asks for a new one instead of using an invisible old box.
        same = (doc is self.doc
                and np.asarray(doc.image).shape[:2] == getattr(self, "_shown_shape", None))
        self.doc = doc
        self.selection_item = None
        if not same:
            self.current_rect_scene = QRectF()
        self._load_image(keep_box=same)

    # ---------- image display ----------
    def _doc_image_normalized(self) -> np.ndarray:
        import numpy as np
        img = np.asarray(self.doc.image).astype(np.float32, copy=False)
        if img.size == 0:
            return img
        m = float(np.nanmax(img))
        if m > 1.0 and np.isfinite(m):
            img = img / m
        return img

    def _load_image(self, keep_box: bool = False):
        """Show the document. keep_box redraws the current sample box on the
        new scene (same image, new display); scene.clear() deletes its item."""
        self.scene.clear()
        self.selection_item = None

        img = self._doc_image_normalized()
        if img is None or img.size == 0:
            from setiastro.saspro.widgets.action_prompt import offer_open_image
            offer_open_image(self, self.tr("No Image"))
            self.reject()
            return
        self._shown_shape = img.shape[:2]

        disp = img.copy()
        if self.auto_stretch and disp.ndim == 3 and disp.shape[2] == 3:
            disp = stretch_color_image(disp, 0.25, linked=False, normalize=False)

        # Build QImage/QPixmap
        if disp.ndim == 2:
            h, w = disp.shape
            qimg = QImage((disp * 255).astype(np.uint8).tobytes(), w, h, w, QImage.Format.Format_Grayscale8)
        else:
            h, w, _ = disp.shape
            qimg = QImage((disp * 255).astype(np.uint8).tobytes(), w, h, 3 * w, QImage.Format.Format_RGB888)

        pix = QPixmap.fromImage(qimg)

        # Add to scene; force scene rect to native image pixels and place at (0,0)
        self.scene.clear()
        self.selection_item = None
        self.pixmap_item = self.scene.addPixmap(pix)
        self.pixmap_item.setPos(0, 0)
        self.pixmap_item.setToolTip(self.tr(
            "Left-click and drag to draw the sample box over empty sky. "
            "A new drag replaces the old box."))
        self.scene.setSceneRect(0, 0, pix.width(), pix.height())

        # Reset and fit (this sets initial view, later showEvent/resizeEvent will refit)
        self.graphics_view.resetTransform()
        self.graphics_view.fitInView(self.pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)
        self.zoom_factor = 1.0
        self._user_zoomed = False
        if keep_box:
            self._draw_box()

    def _draw_box(self):
        """Put the sample box's marker on the scene: the gold crosshair for a
        Find Background pick, the red rectangle otherwise."""
        r = getattr(self, "current_rect_scene", None)
        if r is None or r.isNull():
            return
        if getattr(self, "_box_found", False):
            c = r.center()
            self.selection_item = self._make_screen_stable_crosshair_group(
                c.x(), c.y(), QColor(255, 215, 0))
        else:
            pen = QPen(QColor(255, 0, 0), 2, Qt.PenStyle.SolidLine)
            pen.setCosmetic(True)
            self.selection_item = self.scene.addRect(r, pen)

    def _toggle_auto_stretch(self):
        self.auto_stretch = not self.auto_stretch
        self.btn_toggle_stretch.setText(self.tr("Toggle Auto-Stretch"))
        self._load_image(keep_box=True)    # same image: the box still applies

    # ---------- zoom ----------
    def eventFilter(self, source, event):
        if source is self.graphics_view.viewport():
            et = event.type()
            if self._pan_pos is not None:
                if et == QEvent.Type.MouseMove:
                    pos = event.position().toPoint()
                    delta = pos - self._pan_pos
                    self._pan_pos = pos
                    horizontal = self.graphics_view.horizontalScrollBar()
                    vertical = self.graphics_view.verticalScrollBar()
                    horizontal.setValue(horizontal.value() - delta.x())
                    vertical.setValue(vertical.value() - delta.y())
                    return True
                if et == QEvent.Type.MouseButtonRelease and event.button() == self._pan_button:
                    self._pan_pos = None
                    self._pan_button = Qt.MouseButton.NoButton
                    source.unsetCursor()
                    return True
                if et in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease):
                    return True
            if et == QEvent.Type.MouseButtonPress and not self.drawing:
                button = event.button()
                if button == Qt.MouseButton.MiddleButton or (
                    button == Qt.MouseButton.LeftButton
                    and event.modifiers() & Qt.KeyboardModifier.ControlModifier
                ):
                    self._pan_button = button
                    self._pan_pos = event.position().toPoint()
                    source.setCursor(Qt.CursorShape.ClosedHandCursor)
                    return True
            if et == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                self.drawing = True
                self.origin_scene = self.graphics_view.mapToScene(event.pos())
                if self.selection_item:
                    self.scene.removeItem(self.selection_item)
                    self.selection_item = None
            elif et == QEvent.Type.MouseMove and self.drawing:
                cur = self.graphics_view.mapToScene(event.pos())
                self.current_rect_scene = QRectF(self.origin_scene, cur).normalized()
                if self.selection_item:
                    self.scene.removeItem(self.selection_item)
                pen = QPen(QColor(0, 255, 0), 2, Qt.PenStyle.DashLine)
                self.selection_item = self.scene.addRect(self.current_rect_scene, pen)
            elif et == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton and self.drawing:
                self.drawing = False
                cur = self.graphics_view.mapToScene(event.pos())
                self.current_rect_scene = QRectF(self.origin_scene, cur).normalized()
                if self.selection_item:
                    self.scene.removeItem(self.selection_item)
                if self.current_rect_scene.width() < 10 or self.current_rect_scene.height() < 10:
                    point_at(self.graphics_view, self.tr(
                        "That box is too small. Left-click and drag a bigger box, "
                        "at least 10 × 10 image pixels."))
                    self.selection_item = None
                    self.current_rect_scene = QRectF()
                else:
                    pen = QPen(QColor(255, 0, 0), 2, Qt.PenStyle.SolidLine)
                    self.selection_item = self.scene.addRect(self.current_rect_scene, pen)
                    self._box_found = False
        return super().eventFilter(source, event)

    def _make_screen_stable_crosshair_group(self, cx: float, cy: float, color: QColor | None = None):
        """
        Create a crosshair marker centered at scene/image coords (cx, cy),
        with approximately constant on-screen size regardless of zoom.
        Returns a QGraphicsItemGroup already added to the scene.
        """
        color = color or QColor(255, 215, 0)  # gold

        # Current zoom scale from the view transform
        t = self.graphics_view.transform()
        sx = abs(t.m11()) if abs(t.m11()) > 1e-12 else 1.0
        sy = abs(t.m22()) if abs(t.m22()) > 1e-12 else 1.0

        # Desired on-screen size in pixels
        arm_px = 16.0
        gap_px = 4.0
        box_px = 8.0

        # Convert screen px -> scene units
        arm_x = arm_px / sx
        arm_y = arm_px / sy
        gap_x = gap_px / sx
        gap_y = gap_px / sy
        box_w = box_px / sx
        box_h = box_px / sy

        pen = QPen(color, 2)
        pen.setCosmetic(True)

        h1 = self.scene.addLine(cx - arm_x, cy, cx - gap_x, cy, pen)
        h2 = self.scene.addLine(cx + gap_x, cy, cx + arm_x, cy, pen)
        v1 = self.scene.addLine(cx, cy - arm_y, cx, cy - gap_y, pen)
        v2 = self.scene.addLine(cx, cy + gap_y, cx, cy + arm_y, pen)
        box = self.scene.addRect(QRectF(cx - box_w/2, cy - box_h/2, box_w, box_h), pen)

        group = self.scene.createItemGroup([h1, h2, v1, v2, box])
        group.setZValue(1e6)
        return group

    def _on_find_background(self):
        img = self._doc_image_normalized()
        if img.ndim != 3 or img.shape[2] != 3:
            QMessageBox.warning(self, self.tr("Not RGB"), self.tr(
                "Background Neutralization works on color (RGB) images only. "
                "Click a color image's window to load it here."))
            return

        x, y, w, h = auto_rect_50x50(img)

        # Keep the REAL sample rect for the actual math
        rect_scene = QRectF(float(x), float(y), float(w), float(h))
        self.current_rect_scene = rect_scene
        self._box_found = True

        # Remove previous marker
        if self.selection_item:
            self.scene.removeItem(self.selection_item)
            self.selection_item = None

        # Draw a visible crosshair at the center of the true rect
        cx = rect_scene.center().x()
        cy = rect_scene.center().y()

        self.selection_item = self._make_screen_stable_crosshair_group(
            cx, cy, QColor(255, 215, 0)
        )

        self.scene.update()
        self.graphics_view.viewport().update()

    def _scene_rect_to_image_rect(self) -> tuple[int, int, int, int]:
        if not self.current_rect_scene or self.current_rect_scene.isNull():
            raise ValueError("No selection rectangle defined.")

        # Scene == image pixels (because we setSceneRect to pixmap bounds)
        bounds = self.pixmap_item.boundingRect()
        W = int(bounds.width())
        H = int(bounds.height())

        x = int(max(0.0, min(bounds.width(),  self.current_rect_scene.left())))
        y = int(max(0.0, min(bounds.height(), self.current_rect_scene.top())))
        w = int(max(1.0, min(bounds.width()  - x, self.current_rect_scene.width())))
        h = int(max(1.0, min(bounds.height() - y, self.current_rect_scene.height())))
        return (x, y, w, h)

    # -------- preset emit (grip) --------
    def get_preset(self) -> dict:
        """Emit current state as the BN preset schema (inverse of seed_from_preset).
        Box present (drawn or Find Background) -> rect; nothing drawn -> auto.
        Mirrors the normalization _on_apply records for Replay Last."""
        try:
            rect = self._scene_rect_to_image_rect()
        except Exception:
            return {"mode": "auto"}
        try:
            img = self._doc_image_normalized()
            H, W = img.shape[:2]
            if W > 0 and H > 0:
                x, y, w, h = rect
                return {
                    "mode": "rect",
                    "rect_norm": [
                        float(x) / float(W),
                        float(y) / float(H),
                        float(w) / float(W),
                        float(h) / float(H),
                    ],
                }
        except Exception:
            pass
        return {"mode": "auto"}

    # -------- preset seed (double-click open) --------
    def seed_from_preset(self, p: dict | None):
        """Inverse of get_preset. Rect -> draw sample box; Auto -> clear (finder runs on apply)."""
        p = dict(p or {})
        mode = (p.get("mode") or "auto").lower()

        # Clear any existing selection overlay first.
        if self.selection_item is not None:
            try:
                self.scene.removeItem(self.selection_item)
            except Exception:
                pass
            self.selection_item = None

        if mode != "rect":
            self.current_rect_scene = QRectF()
            return

        rn = p.get("rect_norm")
        try:
            rn = list(rn) if rn is not None else None
        except Exception:
            rn = None
        if not rn or len(rn) != 4:
            self.current_rect_scene = QRectF()
            return

        try:
            bounds = self.pixmap_item.boundingRect()
            W = float(bounds.width()); H = float(bounds.height())
        except Exception:
            self.current_rect_scene = QRectF()
            return
        if W <= 0.0 or H <= 0.0:
            self.current_rect_scene = QRectF()
            return

        x = float(np.clip(float(rn[0]), 0.0, 1.0)) * W
        y = float(np.clip(float(rn[1]), 0.0, 1.0)) * H
        w = max(1.0, float(np.clip(float(rn[2]), 0.0, 1.0)) * W)
        h = max(1.0, float(np.clip(float(rn[3]), 0.0, 1.0)) * H)
        self.current_rect_scene = QRectF(x, y, w, h)
        self._box_found = False

        # Draw the sample rectangle; cosmetic pen keeps it visible at any zoom.
        pen = QPen(QColor(255, 0, 0), 2, Qt.PenStyle.SolidLine)
        pen.setCosmetic(True)
        self.selection_item = self.scene.addRect(self.current_rect_scene, pen)

    def _on_apply(self):
        try:
            rect = self._scene_rect_to_image_rect()
        except Exception:
            point_at(self.graphics_view, self.tr(
                "No sample box yet. Left-click and drag a box over empty sky on this "
                "preview, or click Find Background. Then click Apply Neutralization again."))
            return

        img = self._doc_image_normalized()
        if img.ndim != 3 or img.shape[2] != 3:
            QMessageBox.warning(self, self.tr("Not RGB"), self.tr(
                "Background Neutralization works on color (RGB) images only. "
                "Click a color image's window to load it here."))
            return

        from setiastro.saspro.tool_cores.background_neutral import SPEC
        from setiastro.saspro.ops.tool_registry import ToolContext
        tc = ToolContext()
        out = SPEC.core(img, {"mode": "rect", "rect_px": tuple(rect)}, tc)
        bn_info = tc.info["bn_info"]

        # Destination-mask blend (the shared apply step does it) with the mask as this tool reads it
        m = _active_mask_array_from_doc(self.doc)

        # ---------- Build preset for Replay Last ----------
        preset = None
        try:
            H, W = img.shape[:2]
            x, y, w, h = rect
            if W > 0 and H > 0:
                rect_norm = [
                    float(x) / float(W),
                    float(y) / float(H),
                    float(w) / float(W),
                    float(h) / float(H),
                ]
            else:
                rect_norm = [0.0, 0.0, 1.0, 1.0]

            preset = {"mode": "rect", "rect_norm": rect_norm}

            # Walk up parent chain until we find the main window that carries
            # _last_headless_command
            main = self.parent()
            while main is not None and not hasattr(main, "_last_headless_command"):
                main = main.parent()

            if main is not None:
                try:
                    main._last_headless_command = {
                        "command_id": "background_neutral",
                        "preset": preset,
                    }
                    if hasattr(main, "_log"):
                        main._log(
                            "[Replay] Recorded background_neutral "
                            f"(mode=rect, rect_norm={rect_norm})"
                        )
                except Exception:
                    pass
        except Exception:
            # Fallback: at least record mode
            if preset is None:
                preset = {"mode": "rect"}

        # ---------- Apply edit (include preset in metadata) ----------
        from setiastro.saspro.ops.apply_result import apply_result
        tc.info["how"] = "Find Background" if getattr(self, "_box_found", False) else "drawn box"
        tc.info["edit_metadata"] = {"rect": rect}     # the sample box, as the edit has always recorded it
        apply_result(self.doc, out, spec=SPEC, params=preset if preset is not None else {"mode": "rect"},
                     base=img, mask=m, tc=tc)
        # Dialog stays open so user can apply to other images
        # Refresh to use the now-active document for next operation
        self.close()

    def closeEvent(self, ev):
        self._cleanup_connections()
        super().closeEvent(ev)

    def _cleanup_connections(self):
        # Disconnect active-doc tracking (Fabio hook)
        try:
            if self._connected_current_doc_changed and hasattr(self._main, "currentDocumentChanged"):
                self._main.currentDocumentChanged.disconnect(self._on_active_doc_changed)
        except Exception:
            pass
        self._connected_current_doc_changed = False

        # If you ever add threads/workers later, stop them here too (safe no-ops now)
        try:
            if getattr(self, "_worker", None) is not None:
                try:
                    self._worker.requestInterruption()
                except Exception:
                    pass
            if getattr(self, "_thread", None) is not None:
                self._thread.quit()
                self._thread.wait(500)
        except Exception:
            pass


    def _refresh_document_from_active(self):
        """
        Refresh the dialog's document reference to the currently active document.
        This allows reusing the same dialog on different images.
        """
        try:
            main = self.parent()
            if main and hasattr(main, "_active_doc"):
                new_doc = main._active_doc()
                if new_doc is not None and new_doc is not self.doc:
                    self.doc = new_doc
                    # Refresh the preview image
                    self._load_preview()
        except Exception:
            pass

    def _zoom(self, factor: float):
        self._user_zoomed = True
        cur = self.graphics_view.transform().m11()
        new_scale = cur * factor
        if new_scale < 1e-6 or new_scale > max(8.0, cur):
            return
        center = self.graphics_view.mapToScene(
            self.graphics_view.viewport().rect().center()
        )
        self.graphics_view.scale(factor, factor)
        self.graphics_view.centerOn(center)

    def zoom_in(self):
        self._zoom(1.25)

    def zoom_out(self):
        self._zoom(0.8)

    def _zoom_actual(self):
        self._user_zoomed = True
        center = self.graphics_view.mapToScene(
            self.graphics_view.viewport().rect().center()
        )
        self.graphics_view.resetTransform()
        self.graphics_view.centerOn(center)

    def fit_to_view(self):
        self._user_zoomed = False
        self.graphics_view.resetTransform()
        # Fit the pixmap bounds (not a default huge scene)
        if hasattr(self, "pixmap_item") and self.pixmap_item is not None:
            self.graphics_view.fitInView(self.pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)

    def showEvent(self, e):
        super().showEvent(e)
        # fit + (optionally) seed after the widget is visible and laid out
        QTimer.singleShot(0, self._after_show)

    def _after_show(self):
        self.fit_to_view()
        p = getattr(self, "_pending_preset", None)
        if p is not None:
            self._pending_preset = None
            try:
                self.seed_from_preset(p)
            except Exception:
                pass

    def resizeEvent(self, e):
        super().resizeEvent(e)
        # keep it fitted while the user hasn't manually zoomed
        if not self._user_zoomed:
            self.fit_to_view()

from setiastro.saspro.headless_utils import normalize_headless_main, unwrap_docproxy

def run_background_neutral_via_preset(main, preset=None, target_doc=None):
    from PyQt6.QtWidgets import QMessageBox
    from setiastro.saspro.backgroundneutral import apply_background_neutral_to_doc

    p = dict(preset or {})
    main, doc, _dm = normalize_headless_main(main, target_doc)

    if doc is None or getattr(doc, "image", None) is None:
        from setiastro.saspro.widgets.action_prompt import offer_open_image
        offer_open_image(main or None, _tr("Background Neutralization"))
        return

    apply_background_neutral_to_doc(doc, p)


def open_background_neutral_with_preset(main_window, preset: dict | None = None):
    from PyQt6.QtGui import QIcon

    # Resolve doc: active MDI subwindow first, then docman fallback.
    doc = None
    try:
        sw = main_window.mdi.activeSubWindow()
        if sw is not None:
            doc = getattr(sw.widget(), "document", None)
    except Exception:
        doc = None
    if doc is None:
        dm = getattr(main_window, "doc_manager", getattr(main_window, "docman", None))
        if dm is not None:
            doc = (dm.get_active_document() if hasattr(dm, "get_active_document")
                   else getattr(dm, "active_document", None))
    if doc is None or getattr(doc, "image", None) is None:
        return

    try:
        from setiastro.saspro.resources import neutral_path
        _icon = QIcon(neutral_path)
    except Exception:
        _icon = QIcon()

    dlg = BackgroundNeutralizationDialog(main_window, doc, _icon)

    # Stash preset; seeding runs as the last step in _after_show (after fit and
    # after any activation-driven _load_image reload that would clear the scene).
    try:
        dlg._pending_preset = dict(preset) if preset else None
    except Exception:
        dlg._pending_preset = None

    # Retain against GC (dialog has WA_DeleteOnClose).
    try:
        main_window._bn_preset_dialog = dlg
    except Exception:
        pass

    dlg.show(); dlg.raise_(); dlg.activateWindow()
    return dlg