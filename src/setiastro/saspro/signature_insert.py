#saspro/signature_insert.py
from __future__ import annotations
from setiastro.saspro.widgets.preview_zoom import PreviewZoomBar, zoom_step
from setiastro.saspro.widgets.preview_gestures import is_image_zoom_wheel
import math
import numpy as np

from PyQt6.QtCore import Qt, QTimer, QRectF, QPointF, QSettings, QByteArray, pyqtSignal, QEvent, QRect
from PyQt6.QtGui import (
    QImage, QPixmap, QPainter, QColor, QPen, QTransform, QIcon, QFont, QPainterPath, QFontMetricsF, QFontDatabase, QTextCursor, QTextCharFormat, QBrush, QTextBlockFormat
)
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGridLayout, QGroupBox, QLabel, QPushButton,
    QSlider, QCheckBox, QColorDialog, QComboBox, QFileDialog, QInputDialog, QMenu, QFormLayout, QGraphicsLineItem,
    QMessageBox, QWidget, QGraphicsView, QGraphicsScene, QGraphicsItem,QFontComboBox, QGraphicsTextItem,
    QGraphicsPixmapItem, QGraphicsEllipseItem, QGraphicsRectItem, QSpinBox, QScrollArea, QToolButton, QSizePolicy
)
from setiastro.saspro.help_support import make_help_button
from setiastro.saspro.widgets.factory_reset import (
    make_reset_button, snapshot_controls, restore_controls)
from setiastro.saspro.widgets.guide_hint import point_at
from setiastro.saspro.widgets.action_prompt import Action, ask_action
from setiastro.saspro.widgets.theme_colors import soft_text
from setiastro.saspro.view_drop import install_view_drop


def _qcolor_to_rgba(c: QColor) -> str:
    # store as "#AARRGGBB" so alpha is preserved if you ever want it
    return c.name(QColor.NameFormat.HexArgb)

def _rgba_to_qcolor(s: str, fallback: QColor) -> QColor:
    try:
        c = QColor(s)
        return c if c.isValid() else QColor(fallback)
    except Exception:
        return QColor(fallback)


def _np_to_qimage_rgb(a: np.ndarray) -> QImage:
    a = np.asarray(a, dtype=np.float32)
    a = np.clip(a, 0.0, 1.0)
    if a.ndim == 2:
        a = a[..., None].repeat(3, axis=2)
    if a.shape[2] != 3:
        a = a[:, :, :3]
    u8 = (a * 255.0).astype(np.uint8)
    h, w = u8.shape[:2]
    return QImage(u8.data, w, h, w*3, QImage.Format.Format_RGB888).copy()

def _qimage_to_np_rgba(img: QImage) -> np.ndarray:
    q = img.convertToFormat(QImage.Format.Format_RGBA8888)
    w, h = q.width(), q.height()
    ptr = q.bits(); ptr.setsize(h * q.bytesPerLine())
    buf = np.frombuffer(ptr, dtype=np.uint8).reshape((h, q.bytesPerLine()))
    arr = buf[:, :w*4].reshape((h, w, 4)).astype(np.float32) / 255.0
    return arr

def _anchor_point(base_w: int, base_h: int, ins_w: int, ins_h: int,
                  key: str, mx: int, my: int) -> QPointF:
    # compute top-left anchor by key + margins
    left   = 0 + mx
    right  = base_w - ins_w - mx
    top    = 0 + my
    bottom = base_h - ins_h - my
    center_x = (base_w - ins_w) / 2
    center_y = (base_h - ins_h) / 2
    table = {
        "top_left":      QPointF(left, top),
        "top_center":    QPointF(center_x, top),
        "top_right":     QPointF(right, top),
        "middle_left":   QPointF(left, center_y),
        "center":        QPointF(center_x, center_y),
        "middle_right":  QPointF(right, center_y),
        "bottom_left":   QPointF(left, bottom),
        "bottom_center": QPointF(center_x, bottom),
        "bottom_right":  QPointF(right, bottom),
    }
    return table.get(key, QPointF(right, bottom))  # default BR

# --------------------------- Header helpers (DocManager truth) ---------------------------

def _header_items(header_obj):
    """
    Yield (key, value) pairs from whatever DocManager stored as the header.
    Supports:
      - astropy Header-like (has .cards OR .keys/.get) without importing astropy
      - dict-like (has .items)
      - list/tuple of (k, v) pairs
    """
    if header_obj is None:
        return []

    # dict-like
    items = getattr(header_obj, "items", None)
    if callable(items):
        try:
            return list(header_obj.items())
        except Exception:
            pass

    # astropy Header-like: prefer cards if present
    cards = getattr(header_obj, "cards", None)
    if cards is not None:
        try:
            out = []
            for c in cards:
                k = getattr(c, "keyword", None)
                v = getattr(c, "value", None)
                if k is not None:
                    out.append((k, v))
            return out
        except Exception:
            pass

    # Header-like: keys()+get()
    keys = getattr(header_obj, "keys", None)
    getv = getattr(header_obj, "get", None)
    if callable(keys) and callable(getv):
        try:
            out = []
            for k in header_obj.keys():
                try:
                    out.append((k, header_obj.get(k)))
                except Exception:
                    continue
            return out
        except Exception:
            pass

    # list of pairs
    if isinstance(header_obj, (list, tuple)):
        try:
            out = []
            for it in header_obj:
                if isinstance(it, (list, tuple)) and len(it) >= 2:
                    out.append((it[0], it[1]))
            return out
        except Exception:
            pass

    return []


def _header_to_dict(header_obj) -> dict[str, str]:
    """
    Normalize any header-ish object into {KEY: VALUE_STR}.
    DOES NOT read from disk. Uses what DocManager already has.
    """
    out: dict[str, str] = {}
    for k, v in _header_items(header_obj):
        if k is None:
            continue
        ks = str(k).strip()
        if not ks:
            continue

        # Skip non-meaningful values
        if v is None:
            continue

        vs = str(v).strip()
        if not vs:
            continue

        out[ks] = vs
    return out


def _get_docmanager_header_dict(doc) -> dict[str, str]:
    """
    Pull the *current* header already living in doc.metadata, as maintained by DocManager.
    Priority should match your save logic expectations:
      - wcs_header (if it's a real header object)
      - fits_header
      - original_header
      - header
    """
    meta = getattr(doc, "metadata", None) or {}

    # IMPORTANT: This order matches what you WANT for display:
    # show WCS-enhanced header if present, otherwise fall back.
    for key in ("wcs_header", "fits_header", "original_header", "header"):
        hdr_obj = meta.get(key)
        if hdr_obj is None:
            continue

        d = _header_to_dict(hdr_obj)
        if d:
            return d

    return {}


def apply_signature_preset_to_doc(doc, preset: dict) -> np.ndarray:
    """
    Headless apply of signature/insert using a preset.
    Preset fields (all optional except file_path):
      - file_path: str (PNG recommended; alpha preserved)
      - position:  str in {"top_left","top_center","top_right",
                           "middle_left","center","middle_right",
                           "bottom_left","bottom_center","bottom_right"}
      - margin_x:  int pixels (default 20)
      - margin_y:  int pixels (default 20)
      - scale:     percent (default 100)
      - rotation:  degrees (default 0)
      - opacity:   percent (default 100)
    Returns: RGB float32 image in [0,1]
    """
    fp = str(preset.get("file_path", "")).strip()
    if not fp:
        raise ValueError("Preset missing 'file_path'.")

    # base → RGB
    base = np.asarray(getattr(doc, "image", None), dtype=np.float32)
    if base is None:
        raise RuntimeError("Document has no image.")
    if base.ndim == 2:
        base_rgb = np.repeat(base[:, :, None], 3, axis=2)
    elif base.ndim == 3 and base.shape[2] == 1:
        base_rgb = np.repeat(base, 3, axis=2)
    else:
        base_rgb = base[:, :, :3]
    base_rgb = np.clip(base_rgb, 0, 1)

    # canvas (ARGB32 so we can keep alpha while painting)
    canvas = QImage(base_rgb.shape[1], base_rgb.shape[0], QImage.Format.Format_ARGB32)
    canvas.fill(Qt.GlobalColor.transparent)
    p = QPainter(canvas)
    # draw base first (opaque)
    p.drawImage(QPointF(0, 0), _np_to_qimage_rgb(base_rgb))

    # load insert (alpha preserved)
    ins_img = QImage(fp)
    if ins_img.isNull():
        p.end()
        raise ValueError(f"Could not load insert image: {fp}")

    # parameters
    pos_key = str(preset.get("position", "bottom_right"))
    mx = int(preset.get("margin_x", 20))
    my = int(preset.get("margin_y", 20))
    scale = float(preset.get("scale", 100)) / 100.0
    rotation = float(preset.get("rotation", 0.0))
    opacity = max(0.0, min(1.0, float(preset.get("opacity", 100)) / 100.0))

    # transform: scale + rotate around center, then translate to anchor
    iw, ih = ins_img.width(), ins_img.height()
    aw = max(1, int(round(iw * scale)))
    ah = max(1, int(round(ih * scale)))

    # NOTE: we can let QPainter scale it by world transform (keeps alpha)
    # Compute anchor for the post-transform bounding rect.
    # For rotation, the item’s visual bbox changes; the usual UX expectation is:
    # "put the visual center on the anchor then offset by half of its size".
    # We do: transform about center, then translate so the *visual* top-left hits the anchor.
    t = QTransform()
    t.translate(aw/2, ah/2)
    t.rotate(rotation)
    t.scale(scale, scale)  # scale first or last works since we rotate around center
    t.translate(-iw/2, -ih/2)

    # Find visual bbox of transformed image to compute margins correctly
    transformed_rect = t.mapRect(QRectF(0, 0, iw, ih))
    vis_w, vis_h = transformed_rect.width(), transformed_rect.height()

    anchor = _anchor_point(base_rgb.shape[1], base_rgb.shape[0], int(round(vis_w)), int(round(vis_h)), pos_key, mx, my)

    # Now shift so that the transformed visual top-left lands at anchor
    t2 = QTransform(t)
    t2.translate(anchor.x() - transformed_rect.left(), anchor.y() - transformed_rect.top())

    p.setOpacity(opacity)
    p.setWorldTransform(t2, combine=False)
    p.drawImage(QPointF(0, 0), ins_img)
    p.end()

    # back to numpy (drop alpha → RGB)
    out_rgba = _qimage_to_np_rgba(canvas)
    out_rgb = out_rgba[:, :, :3]
    out_rgb = np.clip(out_rgb, 0.0, 1.0).astype(np.float32, copy=False)
    return out_rgb

# --------------------------- Graphics helpers ---------------------------

class TransformHandle(QGraphicsEllipseItem):
    """
    A small circular handle that sits on the top-right of the item's local
    bounds and allows scale+rotation by dragging. Works for any QGraphicsItem
    that has boundingRect()/setScale()/setRotation().
    """
    def __init__(self, parent_item: QGraphicsItem, scene: QGraphicsScene):
        # Screen pixels, not image pixels: ItemIgnoresTransformations keeps the
        # handle this size at any zoom (a 10-image-pixel dot was under 2 screen
        # pixels on a big image fitted to the window).
        super().__init__(-7, -7, 14, 14)
        self.parent_item = parent_item
        self.scene = scene

        self.setBrush(QColor("blue"))
        self.setPen(QPen(QColor("white"), 1.5))
        self.setCursor(Qt.CursorShape.SizeAllCursor)
        self.setZValue(2)

        self.setFlags(
            QGraphicsItem.GraphicsItemFlag.ItemIsMovable |
            QGraphicsItem.GraphicsItemFlag.ItemIsFocusable |
            QGraphicsItem.GraphicsItemFlag.ItemIgnoresParentOpacity |
            QGraphicsItem.GraphicsItemFlag.ItemIsSelectable |
            QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations
        )
        self.setAcceptedMouseButtons(Qt.MouseButton.LeftButton)
        self.setAcceptHoverEvents(True)

        self.initial_distance = None
        self.initial_angle = None
        self.initial_scale = max(0.05, float(self.parent_item.scale()) if hasattr(self.parent_item, "scale") else 1.0)

        scene.addItem(self)
        self.update_position()

    def update_position(self):
        corner = self.parent_item.boundingRect().topRight()
        scene_corner = self.parent_item.mapToScene(corner)
        self.setPos(scene_corner)

    def mousePressEvent(self, e):
        center = self.parent_item.mapToScene(self.parent_item.boundingRect().center())
        delta = self.scenePos() - center
        self.initial_distance = math.hypot(delta.x(), delta.y())
        self.initial_angle = math.degrees(math.atan2(delta.y(), delta.x()))
        sc = getattr(self.parent_item, "scale", None)
        self.initial_scale = sc() if callable(sc) else 1.0
        # Remember the rotation the item already has, so a drag adds to it
        # instead of resetting it (e.g. after "Rotate +90°").
        rot = getattr(self.parent_item, "rotation", None)
        self.initial_rotation = rot() if callable(rot) else 0.0
        e.accept()

    def mouseMoveEvent(self, e):
        center = self.parent_item.mapToScene(self.parent_item.boundingRect().center())
        new_pos = e.scenePos()       # mapToScene(e.pos()) is wrong for a zoom-proof item
        delta = new_pos - center
        dist = math.hypot(delta.x(), delta.y())
        ang  = math.degrees(math.atan2(delta.y(), delta.x()))

        # scale
        s = (dist / self.initial_distance) if self.initial_distance else 1.0
        new_scale = max(0.05, float(self.initial_scale) * s)
        if hasattr(self.parent_item, "setScale"):
            self.parent_item.setScale(new_scale)

        # rotate: add the drag angle to the item's starting rotation.
        # Hold Ctrl (Cmd on macOS) to snap to 15° steps.
        if hasattr(self.parent_item, "setRotation"):
            new_rot = self.initial_rotation + (ang - self.initial_angle)
            if e.modifiers() & Qt.KeyboardModifier.ControlModifier:
                new_rot = round(new_rot / 15.0) * 15.0
            self.parent_item.setRotation(new_rot % 360.0)

        self.update_position()
        e.accept()

    def mouseReleaseEvent(self, e):
        self.initial_distance = None
        self.initial_angle = None
        sc = getattr(self.parent_item, "scale", None)
        self.initial_scale = sc() if callable(sc) else 1.0
        e.accept()

class OutlinedTextItem(QGraphicsTextItem):
    """
    Text item that paints a solid fill with an optional outline.
    It still supports selection/transform/opacity like other items.
    """
    def __init__(self, text: str, font: QFont, fill: QColor, outline: QColor | None, outline_w: float = 0.0):
        super().__init__(text)
        self._font = font
        # Line spacing, % of the font's own. 100 leaves Qt's layout untouched.
        self._line_pct = 100
        self._fill = QColor(fill)
        self._outline = QColor(outline) if outline else None
        self._outline_w = float(max(0.0, outline_w))
        self.setFont(font)
        self.setDefaultTextColor(self._fill)

        self.setFlags(
            QGraphicsItem.GraphicsItemFlag.ItemIsMovable |
            QGraphicsItem.GraphicsItemFlag.ItemIsSelectable |
            QGraphicsItem.GraphicsItemFlag.ItemIsFocusable |
            QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges
        )
        self.setTransformOriginPoint(self.boundingRect().center())
        self.setZValue(1)

    def _raw_line_height(self) -> float:
        """One line as Qt's text layout measures it, ceil(ascent + descent + leading):
        what a ProportionalHeight line height is a percentage of. Read off the laid-out
        first line; QFontMetricsF's figures round differently for some fonts."""
        try:
            lay = self.document().firstBlock().layout()
            if lay is not None and lay.lineCount() > 0:
                ln = lay.lineAt(0)
                return float(math.ceil(ln.ascent() + ln.descent() + ln.leading()))
        except Exception:
            pass
        fm = QFontMetricsF(self.font())
        return float(math.ceil(fm.ascent() + fm.descent() + fm.leading()))

    def _line_pitch(self) -> float:
        """Baseline to baseline for the outline path, the same as the document's lines."""
        if self._line_pct == 100:
            return QFontMetricsF(self._font).lineSpacing()
        return self._raw_line_height() * self._line_pct / 100.0

    def _apply_line_spacing(self):
        """Give every block the line height. Blocks added later (Enter while editing
        on the canvas) inherit it from the block they split."""
        fmt = QTextBlockFormat()
        if self._line_pct == 100:
            fmt.setLineHeight(0.0, QTextBlockFormat.LineHeightTypes.SingleHeight.value)
        else:
            fmt.setLineHeight(float(self._line_pct), QTextBlockFormat.LineHeightTypes.ProportionalHeight.value)
        cur = QTextCursor(self.document())
        cur.select(QTextCursor.SelectionType.Document)
        cur.mergeBlockFormat(fmt)
        self.update()

    def set_line_spacing(self, pct: int):
        pct = int(max(10, min(400, int(pct))))
        if pct == self._line_pct:
            return
        self.prepareGeometryChange()     # boundingRect depends on it below 100 %
        self._line_pct = pct
        self._apply_line_spacing()

    def setPlainText(self, text: str):
        super().setPlainText(text)
        if self._line_pct != 100:        # new text comes in with default block formats
            self._apply_line_spacing()

    def boundingRect(self) -> QRectF:
        r = super().boundingRect()
        pct = getattr(self, "_line_pct", 100)
        if pct < 100:
            # Below 100 % a line's box is shorter than its glyphs, so the last line's
            # descenders hang below the document; without this they are clipped.
            r = r.adjusted(0.0, 0.0, 0.0, self._raw_line_height() * (100 - pct) / 100.0)
        return r

    # simple multi-line path builder
    def _text_path(self) -> QPainterPath:
        path = QPainterPath()
        fm = QFontMetricsF(self._font)
        lh = self._line_pitch()
        y = 0.0
        for i, line in enumerate(self.toPlainText().splitlines() or [""]):
            # baseline at +ascent for each line
            path.addText(0, y + fm.ascent(), self._font, line)
            y += lh
        return path

    def paint(self, painter, option, widget=None):
        # draw fill as normal (fast)
        if not self._outline or self._outline_w <= 0.0:
            return super().paint(painter, option, widget)

        # with outline: draw a vector path so the stroke is crisp after scaling
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        path = self._text_path()

        # center origin like the base class would—translate so (0,0) is our item’s top-left
        painter.translate(self.boundingRect().topLeft())

        pen = QPen(self._outline, max(0.0, self._outline_w), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(QBrush(self._fill))
        painter.drawPath(path)

        painter.restore()

    # accessors used by the controls
    def set_fill(self, c: QColor):
        self._fill = QColor(c)
        self.setDefaultTextColor(self._fill)
        self.update()

    def set_outline(self, c: QColor | None, w: float):
        self._outline = QColor(c) if c else None
        self._outline_w = float(max(0.0, w))
        self.update()

    def set_font(self, f: QFont):
        self._font = f
        self.setFont(f)
        self.update()

    # A click or drag anywhere on the text moves it; double-click types in it.
    # (Always editable, a drag inside the text selected letters, so only a thin
    # border a few image pixels wide moved the item.)
    def mouseDoubleClickEvent(self, e):
        # The Technical Card's text is built from the header, not typed.
        if (self.textInteractionFlags() == Qt.TextInteractionFlag.NoTextInteraction
                and not isinstance(self.parentItem(), TechCardItem)):
            self.setTextInteractionFlags(Qt.TextInteractionFlag.TextEditorInteraction)
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            pos = self.document().documentLayout().hitTest(e.pos(), Qt.HitTestAccuracy.FuzzyHit)
            if pos >= 0:
                cur = self.textCursor()
                cur.setPosition(pos)
                self.setTextCursor(cur)
            e.accept()
            return
        super().mouseDoubleClickEvent(e)

    def _stop_editing(self):
        cur = self.textCursor()
        if cur.hasSelection():
            cur.clearSelection()
            self.setTextCursor(cur)
        self.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)

    def focusOutEvent(self, e):
        super().focusOutEvent(e)
        # A popup or switching windows keeps the typing going.
        if e.reason() not in (Qt.FocusReason.PopupFocusReason,
                              Qt.FocusReason.ActiveWindowFocusReason):
            if self.textInteractionFlags() != Qt.TextInteractionFlag.NoTextInteraction:
                self._stop_editing()

    def keyPressEvent(self, e):
        # Esc ends typing; while typing it must not reach the dialog and close it.
        if (e.key() == Qt.Key.Key_Escape
                and self.textInteractionFlags() != Qt.TextInteractionFlag.NoTextInteraction):
            self._stop_editing()
            self.clearFocus()
            e.accept()
            return
        super().keyPressEvent(e)



class InsertView(QGraphicsView):
    """Pannable view + mouse wheel zoom, with a right-click menu on inserts."""
    def __init__(self, scene: QGraphicsScene, owner: "SignatureInsertDialogPro"):
        super().__init__(scene)
        self.owner = owner
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.zoom_factor = 1.0
        self.min_zoom, self.max_zoom = 0.10, 10.0

    # --- zoom/pan ---
    def wheelEvent(self, e):
        if is_image_zoom_wheel(e):
            step = 1.15 if e.angleDelta().y() > 0 else 1/1.15
            self.set_zoom(self.zoom_factor * step)
            e.accept()
            return
        super().wheelEvent(e)

    def set_zoom(self, z):
        z = zoom_step(self.zoom_factor, z / self.zoom_factor, self.min_zoom, self.max_zoom)
        self.zoom_factor = z
        self.setTransform(QTransform().scale(z, z))

    def zoom_in(self):  self.set_zoom(self.zoom_factor * 1.15)
    def zoom_out(self): self.set_zoom(self.zoom_factor / 1.15)
    def fit_to_view(self):
        r = self.scene().itemsBoundingRect()
        if r.isEmpty(): return
        self.fitInView(r, Qt.AspectRatioMode.KeepAspectRatio)
        self.zoom_factor = abs(self.transform().m11())

    def contextMenuEvent(self, e):
        scene_pos = self.mapToScene(e.pos())
        item = self.scene().itemAt(scene_pos, self.transform())

        if item is None:
            return super().contextMenuEvent(e)

        # 1) If user clicked the child rect (bounding box) -> use the parent pixmap insert
        if isinstance(item, QGraphicsRectItem) and item.parentItem() in self.owner.inserts:
            item = item.parentItem()

        # 2) If user clicked *inside* a TechCard (bg/border/text) -> walk up to TechCardItem
        # (TechCardItem is a parent of its bg/border/text children)
        p = item
        while p is not None and not isinstance(p, TechCardItem):
            p = p.parentItem()
        if isinstance(p, TechCardItem):
            item = p

        # 3) Determine if this is a snap-eligible insert
        is_pix_insert = isinstance(item, QGraphicsPixmapItem) and item in self.owner.inserts
        is_text_insert = isinstance(item, QGraphicsTextItem)  # includes OutlinedTextItem
        is_tech_card = isinstance(item, TechCardItem)

        if not (is_pix_insert or is_text_insert or is_tech_card):
            return super().contextMenuEvent(e)

        # 4) Build one menu
        m = QMenu(self)
        # Same labels as the dialog's Send to Position buttons; owner.tr so they
        # share that context and its translations.
        tr = self.owner.tr
        pos = (
            ("top_left",      tr("Top Left")),
            ("top_center",    tr("Top Center")),
            ("top_right",     tr("Top Right")),
            ("middle_left",   tr("Middle Left")),
            ("center",        tr("Center")),
            ("middle_right",  tr("Middle Right")),
            ("bottom_left",   tr("Bottom Left")),
            ("bottom_center", tr("Bottom Center")),
            ("bottom_right",  tr("Bottom Right")),
        )
        group = self.owner._selected_overlays()
        if not any(item is g for g in group):
            group = [item]
        for key, label in pos:
            m.addAction(label, lambda k=key, g=group: self.owner._send_items_to_position(g, k))

        if len(group) >= 2:
            am = m.addMenu(tr("Align"))
            for key, label in (("left", tr("Align Left")), ("hcenter", tr("Align Center")),
                               ("right", tr("Align Right")), ("top", tr("Align Top")),
                               ("vcenter", tr("Align Middle")), ("bottom", tr("Align Bottom"))):
                am.addAction(label, lambda k=key: self.owner._align_selected(k))

        m.exec(e.globalPos())
        e.accept()


class TechCardItem(QGraphicsItem):
    def __init__(self, text_item: OutlinedTextItem):
        super().__init__()
        self.bg = QGraphicsRectItem(self)
        self.border = QGraphicsRectItem(self)
        self.text = text_item
        self.text.setParentItem(self)

        self.padding = 16
        self.bg_color = QColor(0, 0, 0)
        self.bg_opacity = 0.55

        self.border_enabled = True
        self.border_pen = QPen(QColor("white"), 2, Qt.PenStyle.SolidLine)
        self.border_pen.setCosmetic(True)

        # ✅ correct: QPen/QBrush objects
        self.bg.setPen(QPen(Qt.PenStyle.NoPen))
        self.bg.setBrush(QBrush(self.bg_color))
        self.bg.setOpacity(self.bg_opacity)

        self.border.setBrush(QBrush(Qt.BrushStyle.NoBrush))
        self.border.setPen(self.border_pen)
        self.border.setVisible(self.border_enabled)

        self.setFlags(
            QGraphicsItem.GraphicsItemFlag.ItemIsMovable |
            QGraphicsItem.GraphicsItemFlag.ItemIsSelectable |
            QGraphicsItem.GraphicsItemFlag.ItemIsFocusable |
            QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges
        )
        self.setZValue(1)
        self._rebuild_geometry()


    def boundingRect(self) -> QRectF:
        # union of child rects (border covers bg; include text)
        r = QRectF()
        r = r.united(self.bg.rect())
        r = r.united(self.border.rect())
        r = r.united(self.text.mapRectToParent(self.text.boundingRect()))
        return r

    def paint(self, painter, option, widget=None):
        # children paint themselves
        pass

    def set_padding(self, px: int):
        self.padding = max(0, int(px))
        self._rebuild_geometry()

    def set_background(self, c: QColor, opacity: float):
        self.bg_color = QColor(c)
        self.bg_opacity = max(0.0, min(1.0, float(opacity)))
        self.bg.setBrush(QBrush(self.bg_color))
        self.bg.setOpacity(self.bg_opacity)

    def set_border(self, enabled: bool, pen: QPen):
        self.border_enabled = bool(enabled)
        self.border_pen = QPen(pen)
        self.border_pen.setCosmetic(True)
        self.border.setVisible(self.border_enabled)
        self.border.setPen(self.border_pen)

    def set_text(self, s: str):
        self.text.setPlainText(s)
        self._rebuild_geometry()

    def _rebuild_geometry(self):
        self.prepareGeometryChange()  # <-- move to top

        self.text.setPos(QPointF(self.padding, self.padding))
        tr = self.text.mapRectToParent(self.text.boundingRect())

        w = tr.width() + 2 * self.padding
        h = tr.height() + 2 * self.padding

        rect = QRectF(0, 0, w, h)
        self.bg.setRect(rect)
        self.border.setRect(rect)

        self.setTransformOriginPoint(rect.center())
        self.update()

class CollapsibleSection(QWidget):
    toggled = pyqtSignal(bool)

    def __init__(self, title: str, content: QWidget, parent=None, expanded: bool = True):
        super().__init__(parent)
        self._content = content

        self.btn = QToolButton(self)
        self.btn.setText(title)
        self.btn.setCheckable(True)
        self.btn.setChecked(expanded)
        self.btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.btn.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        self.btn.clicked.connect(self._on_toggled)

        self._content.setVisible(expanded)
        self._content.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        lay.addWidget(self.btn)
        lay.addWidget(self._content)

    def _on_toggled(self, checked: bool):
        self.btn.setArrowType(Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow)
        self._content.setVisible(checked)
        self.toggled.emit(checked)

    def setExpanded(self, expanded: bool):
        self.btn.setChecked(expanded)
        self._on_toggled(expanded)

    def isExpanded(self) -> bool:
        return self.btn.isChecked()

# --------------------------- Main dialog ---------------------------

class SignatureInsertDialogPro(QDialog):
    """
    Add one or more overlays (“signatures/inserts”) on top of the active doc,
    transform them interactively, then bake into the doc.
    """
    def __init__(self, parent, doc, icon: QIcon | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Signature / Insert"))
        self.setWindowFlag(Qt.WindowType.Window, True)
        import platform
        if platform.system() == "Darwin":
            self.setWindowFlag(Qt.WindowType.Tool, True)  
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setModal(False)
        self.settings = QSettings()  # match the rest of your app if you already use QSettings elsewhere
        self._persist_prefix = "signature_insert"        # settings namespace for this dialog        
        try:
            self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        except Exception:
            pass  # older PyQt6 versions        
        if icon:
            try: self.setWindowIcon(icon)
            except Exception as e:
                import logging
                logging.debug(f"Exception suppressed: {type(e).__name__}: {e}")

        self.doc = doc
        self.scene = QGraphicsScene(self)
        self.view  = InsertView(self.scene, self)

        self.inserts: list[QGraphicsPixmapItem] = []
        self.bounding_boxes: list[QGraphicsRectItem] = []
        self.bounding_boxes_enabled = True
        self.bounding_box_pen = QPen(QColor("red"), 2, Qt.PenStyle.DashLine)
        self.bounding_box_pen.setCosmetic(True)
        self.text_inserts: list[OutlinedTextItem] = []
        self.scene.selectionChanged.connect(self._on_selection_changed)
        # Handle sync timer (keeps the handle parked on the item corner)
        self._timer = QTimer(self); self._timer.timeout.connect(self._sync_handles); self._timer.start(16)
        self.tech_card_item: TechCardItem | None = None
        self.tech_card_text: OutlinedTextItem | None = None
        self.tech_fields_order: list[str] = []
        self.tech_fields_enabled: set[str] = set()
        self.tech_bg_color = QColor(0, 0, 0)
        self.tech_border_color = QColor("white")
        self.tech_text_fill = QColor("white")
        self.tech_text_outline = QColor("black")

        self._build_ui()
        # Factory state for Reset, before saved settings load. Not captured:
        # the section fold buttons (view state) and the tech-card field
        # pickers (rebuilt from the header); the font is kept as a QFont.
        self._factory = snapshot_controls(
            self, exclude=[self.font_box, self.cmb_tech_field, self.cmb_tech_order]
            + [sec.btn for sec in self._collapsible_sections.values()])
        self._factory_font = QFont(self.font_box.currentFont())
        self._factory_box_color = QColor(self.bounding_box_pen.color())
        self._factory_callout_color = QColor(self._callout_color)
        self._load_persistent_ui()
        self._wire_persistence_signals()
        
        self._update_base_image()
        self._tech_init_catalog()
        self.resize(1000, 680)

    # -------- UI ----------
    def _build_ui(self):
        root = QHBoxLayout(self)

        # ------------------------------------------------------------------
        # Callout state
        # ------------------------------------------------------------------
        self._callout_color = QColor("white")
        self._callout_draw_mode = False
        self._callout_drag_start_scene = None
        self._callout_preview_rect_item = None
        self._callout_items_by_insert = {}   # {insert_item: {"source_rect", "rect_item", "line1", "line2"}}

        # ------------------------------------------------------------------
        # Left panel layout (will hold collapsible sections)
        # ------------------------------------------------------------------
        col = QVBoxLayout()
        self.left_panel_layout = col
        self._collapsible_sections = {}

        # ---- Load / Add ----------------------------------------------------
        self.grp_load = QWidget(self)
        load_lay = QVBoxLayout(self.grp_load)
        load_lay.setContentsMargins(0, 0, 0, 0)
        load_lay.setSpacing(6)

        alpha_hint = QLabel(
            self.tr("Tip: Transparent signatures — use “Load from File” to preserve PNG alpha. "
            "Loading from View uses RGB (no alpha).")
        )
        alpha_hint.setStyleSheet("color:#e0b000;")
        alpha_hint.setWordWrap(True)
        load_lay.addWidget(alpha_hint)

        row_load = QGridLayout()

        b_from_view = QPushButton(self.tr("Load Insert from View…"))
        self.btn_insert_from_view = b_from_view
        b_from_view.setToolTip(self.tr(
            "Add another open image as an overlay. It comes in as RGB, without transparency."))
        b_from_view.clicked.connect(self._load_from_view)
        # a view dragged by its ⧉ tab is added as the picker would add it;
        # this image itself is refused, as the picker leaves it out
        install_view_drop(b_from_view, lambda dv: self._add_insert_from_doc(dv.proxy),
                          accept=lambda dv: dv.proxy is not self.doc)

        b_from_file = QPushButton(self.tr("Load Insert from File…"))
        b_from_file.setToolTip(self.tr(
            "Add a PNG, JPG or TIFF file as an overlay. Use a PNG to keep a transparent "
            "background, for example a signature or logo."))
        b_from_file.clicked.connect(self._load_from_file)

        self.btn_create_from_current = QPushButton(self.tr("Create Insert from Current…"))
        self.btn_create_from_current.setToolTip(self.tr(
            "Copy a region of this image, enlarged 3×, as a new overlay. Choose whether to link "
            "it with a callout, then drag a box on the image (right-click cancels)."))
        self.btn_create_from_current.clicked.connect(self._begin_create_insert_from_current)

        row_load.addWidget(b_from_view, 0, 0)
        row_load.addWidget(b_from_file, 0, 1)
        row_load.addWidget(self.btn_create_from_current, 1, 0, 1, 2)

        load_lay.addLayout(row_load)

        # ---- Text ----------------------------------------------------------
        txt_grp = QGroupBox(self.tr("Text"))
        self.grp_text = txt_grp
        tg = QGridLayout(txt_grp)

        self.btn_add_text = QPushButton(self.tr("Add Text…"))
        self.btn_edit_text = QPushButton(self.tr("Edit Selected…"))
        self.btn_edit_text.setEnabled(False)
        self.btn_add_text.clicked.connect(self._add_text_dialog)
        self.btn_edit_text.clicked.connect(self._edit_selected_text)

        tg.addWidget(self.btn_add_text, 0, 0)
        tg.addWidget(self.btn_edit_text, 0, 1)

        self.font_box = QFontComboBox()
        self.font_box.setCurrentFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.GeneralFont))
        self.font_size = QSpinBox()
        self.font_size.setRange(4, 512)
        self.font_size.setValue(36)
        self.chk_bold = QCheckBox(self.tr("Bold"))
        self.chk_italic = QCheckBox(self.tr("Italic"))

        self.btn_fill = QPushButton(self.tr("Fill Color…"))
        self.btn_outline = QPushButton(self.tr("Outline Color…"))
        self.outline_w = QSpinBox()
        self.outline_w.setRange(0, 30)
        self.outline_w.setValue(0)
        self.line_spacing = QSpinBox()
        self.line_spacing.setRange(30, 300)
        self.line_spacing.setSingleStep(5)
        self.line_spacing.setSuffix(" %")
        self.line_spacing.setValue(100)
        self.line_spacing.setToolTip(
            self.tr("Distance between lines, as a percentage of the font's own line spacing.\n"
            "Some fonts build in very tall line spacing (Sans Serif Collection, Javanese Text, "
            "Gabriola), so their lines look double-spaced; lower this to bring them together."))

        self.font_box.currentFontChanged.connect(lambda _: self._apply_text_controls_to_selected())
        self.font_size.valueChanged.connect(lambda _: self._apply_text_controls_to_selected())
        self.chk_bold.stateChanged.connect(lambda _: self._apply_text_controls_to_selected())
        self.chk_italic.stateChanged.connect(lambda _: self._apply_text_controls_to_selected())
        self.btn_fill.clicked.connect(self._pick_text_fill)
        self.btn_outline.clicked.connect(self._pick_text_outline)
        self.outline_w.valueChanged.connect(lambda _: self._apply_text_controls_to_selected())
        self.line_spacing.valueChanged.connect(lambda _: self._apply_text_controls_to_selected())

        tg.addWidget(QLabel(self.tr("Font")), 1, 0)
        tg.addWidget(self.font_box, 1, 1)
        tg.addWidget(QLabel(self.tr("Size")), 2, 0)
        tg.addWidget(self.font_size, 2, 1)
        tg.addWidget(self.chk_bold, 3, 0)
        tg.addWidget(self.chk_italic, 3, 1)
        tg.addWidget(self.btn_fill, 4, 0)
        tg.addWidget(self.btn_outline, 4, 1)
        tg.addWidget(QLabel(self.tr("Outline (px)")), 5, 0)
        tg.addWidget(self.outline_w, 5, 1)
        tg.addWidget(QLabel(self.tr("Line spacing")), 6, 0)
        tg.addWidget(self.line_spacing, 6, 1)

        self.btn_add_text.setToolTip(self.tr(
            "Type text to place on the image. It appears in the center, in the font and colors "
            "set below."))
        self.btn_edit_text.setToolTip(self.tr(
            "Change the wording of the selected text. You can also double-click a text item on "
            "the image and type in it (Esc or a click elsewhere ends typing)."))
        tip = self.tr("Font for new text and the selected text. The Technical Card uses it too "
                      "(click Build / Update).")
        self.font_box.setToolTip(tip); tg.itemAtPosition(1, 0).widget().setToolTip(tip)
        tip = self.tr("Text size in points (4 to 512), for new text and the selected text.")
        self.font_size.setToolTip(tip); tg.itemAtPosition(2, 0).widget().setToolTip(tip)
        self.btn_fill.setToolTip(self.tr(
            "Main color of new text and the selected text, including the Technical Card's "
            "text when the card is selected."))
        self.btn_outline.setToolTip(self.tr(
            "Color of the outline around each letter (new text, the selected text, and the "
            "Technical Card when selected). It shows only when Outline (px) is above 0."))
        tip = self.tr("Outline thickness around each letter, in pixels; 0 = none. An outline keeps "
                      "light text readable over bright nebulosity.")
        self.outline_w.setToolTip(tip); tg.itemAtPosition(5, 0).widget().setToolTip(tip)
        tg.itemAtPosition(6, 0).widget().setToolTip(self.line_spacing.toolTip())

        # ---- Tech Card -----------------------------------------------------
        tech_grp = QGroupBox(self.tr("Technical Card"))
        self.grp_tech_card = tech_grp
        tc = QGridLayout(tech_grp)

        self.cb_tech = QCheckBox(self.tr("Enable Tech Card"))
        self.cb_tech.stateChanged.connect(self._tech_toggle)

        self.btn_tech_build = QPushButton(self.tr("Build / Update"))
        self.btn_tech_build.clicked.connect(self._tech_rebuild)

        self.btn_tech_reset = QPushButton(self.tr("Reset"))
        self.btn_tech_reset.clicked.connect(self._tech_reset_defaults)

        tc.addWidget(self.cb_tech, 0, 0, 1, 2)
        tc.addWidget(self.btn_tech_build, 0, 2)
        tc.addWidget(self.btn_tech_reset, 0, 3)

        self.cmb_tech_field = QComboBox()
        self.btn_tech_add_field = QPushButton(self.tr("Add Field"))
        self.btn_tech_remove_field = QPushButton(self.tr("Remove Field"))
        self.btn_tech_up = QPushButton(self.tr("Up"))
        self.btn_tech_down = QPushButton(self.tr("Down"))

        self.btn_tech_add_field.clicked.connect(self._tech_add_field)
        self.btn_tech_remove_field.clicked.connect(self._tech_remove_field)
        self.btn_tech_up.clicked.connect(lambda: self._tech_move_field(-1))
        self.btn_tech_down.clicked.connect(lambda: self._tech_move_field(+1))

        tc.addWidget(QLabel(self.tr("Fields")), 1, 0)
        tc.addWidget(self.cmb_tech_field, 1, 1, 1, 2)
        tc.addWidget(self.btn_tech_add_field, 1, 3)

        self.cmb_tech_order = QComboBox()
        tc.addWidget(QLabel(self.tr("Order")), 2, 0)
        tc.addWidget(self.cmb_tech_order, 2, 1, 1, 2)

        btns = QHBoxLayout()
        btns.addWidget(self.btn_tech_remove_field)
        btns.addWidget(self.btn_tech_up)
        btns.addWidget(self.btn_tech_down)
        w_btns = QWidget()
        w_btns.setLayout(btns)
        tc.addWidget(w_btns, 2, 3)

        self.cb_tech_hide_empty = QCheckBox(self.tr("Hide empty fields"))
        self.cb_tech_hide_empty.setChecked(True)
        self.cb_tech_hide_empty.stateChanged.connect(lambda: self._tech_rebuild(live=True))
        tc.addWidget(self.cb_tech_hide_empty, 3, 0, 1, 2)

        self.sp_tech_padding = QSpinBox()
        self.sp_tech_padding.setRange(0, 200)
        self.sp_tech_padding.setValue(16)
        self.sp_tech_padding.valueChanged.connect(lambda: self._tech_rebuild(live=True))

        self.sl_tech_bg_opacity = QSlider(Qt.Orientation.Horizontal)
        self.sl_tech_bg_opacity.setRange(0, 100)
        self.sl_tech_bg_opacity.setValue(55)
        self.sl_tech_bg_opacity.valueChanged.connect(lambda: self._tech_rebuild(live=True))

        self.cb_tech_border = QCheckBox(self.tr("Border"))
        self.cb_tech_border.setChecked(True)
        self.cb_tech_border.stateChanged.connect(lambda: self._tech_rebuild(live=True))

        self.sp_tech_border_w = QSpinBox()
        self.sp_tech_border_w.setRange(0, 30)
        self.sp_tech_border_w.setValue(2)
        self.sp_tech_border_w.valueChanged.connect(lambda: self._tech_rebuild(live=True))

        self.cmb_tech_border_style = QComboBox()
        self.cmb_tech_border_style.addItems(["Solid", "Dash", "Dot", "DashDot", "DashDotDot"])
        self.cmb_tech_border_style.currentIndexChanged.connect(lambda: self._tech_rebuild(live=True))

        self.btn_tech_bg = QPushButton(self.tr("BG Color…"))
        self.btn_tech_bg.clicked.connect(self._tech_pick_bg)
        self.btn_tech_border_color = QPushButton(self.tr("Border Color…"))
        self.btn_tech_border_color.clicked.connect(self._tech_pick_border)

        tc.addWidget(QLabel(self.tr("Padding")), 4, 0)
        tc.addWidget(self.sp_tech_padding, 4, 1)
        tc.addWidget(QLabel(self.tr("BG Opacity")), 5, 0)
        tc.addWidget(self.sl_tech_bg_opacity, 5, 1, 1, 3)
        tc.addWidget(self.btn_tech_bg, 4, 2)
        tc.addWidget(self.btn_tech_border_color, 4, 3)
        tc.addWidget(self.cb_tech_border, 6, 0)
        tc.addWidget(QLabel(self.tr("Width")), 6, 1)
        tc.addWidget(self.sp_tech_border_w, 6, 2)
        tc.addWidget(self.cmb_tech_border_style, 6, 3)

        self.cb_tech.setToolTip(self.tr(
            "Show a card listing this image's header values (object, date, exposure, filter...). "
            "It starts at the top left; move it like any other overlay."))
        self.btn_tech_build.setToolTip(self.tr(
            "Redraw the card with the current fields, font and outline. Most card style changes "
            "update it on their own."))
        self.btn_tech_reset.setToolTip(self.tr(
            "Put the card's field list and style back to their defaults. Other sections are not "
            "changed."))
        tip = self.tr("Every FITS header keyword of this image, plus File, Size, Bit Depth and "
                      "Mono. Pick one, then click Add Field to put it on the card.")
        self.cmb_tech_field.setToolTip(tip); tc.itemAtPosition(1, 0).widget().setToolTip(tip)
        self.btn_tech_add_field.setToolTip(self.tr("Add the field picked in Fields to the bottom of the card."))
        tip = self.tr("The fields on the card, top to bottom. Pick one here, then use Remove "
                      "Field, Up or Down.")
        self.cmb_tech_order.setToolTip(tip); tc.itemAtPosition(2, 0).widget().setToolTip(tip)
        self.btn_tech_remove_field.setToolTip(self.tr("Take the field picked in Order off the card."))
        self.btn_tech_up.setToolTip(self.tr("Move the field picked in Order one line up."))
        self.btn_tech_down.setToolTip(self.tr("Move the field picked in Order one line down."))
        self.cb_tech_hide_empty.setToolTip(self.tr(
            "Leave out fields that have no value in this image's header. Off: they show as a "
            "name with nothing after it."))
        tip = self.tr("Space between the card's text and its edge, in pixels.")
        self.sp_tech_padding.setToolTip(tip); tc.itemAtPosition(4, 0).widget().setToolTip(tip)
        tip = self.tr("How solid the card's background is: 0 = fully see-through, 100 = solid.")
        self.sl_tech_bg_opacity.setToolTip(tip); tc.itemAtPosition(5, 0).widget().setToolTip(tip)
        self.btn_tech_bg.setToolTip(self.tr("Background color of the card (default black)."))
        self.btn_tech_border_color.setToolTip(self.tr("Color of the card's border (default white)."))
        tip = self.tr("Border line width in pixels; 0 hides the border.")
        self.sp_tech_border_w.setToolTip(tip); tc.itemAtPosition(6, 1).widget().setToolTip(tip)
        self.cmb_tech_border_style.setToolTip(self.tr("Line style of the card's border."))

        # ---- Transform -----------------------------------------------------
        grp = QGroupBox(self.tr("Transform"))
        self.grp_transform = grp
        g = QGridLayout(grp)

        b_rot = QPushButton(self.tr("Rotate +90°"))
        b_rot.setToolTip(self.tr(
            "Turn the selected overlays (images, text, the Technical Card) 90° clockwise."))
        b_rot.clicked.connect(self._rotate_selected)
        g.addWidget(b_rot, 0, 0, 1, 2)

        g.addWidget(QLabel(self.tr("Scale (%)")), 1, 0)
        self.sl_scale = QSlider(Qt.Orientation.Horizontal)
        self.sl_scale.setRange(10, 400)
        self.sl_scale.setValue(100)
        self.sl_scale.valueChanged.connect(self._scale_selected)
        g.addWidget(self.sl_scale, 1, 1)

        g.addWidget(QLabel(self.tr("Opacity (%)")), 2, 0)
        self.sl_opacity = QSlider(Qt.Orientation.Horizontal)
        self.sl_opacity.setRange(0, 100)
        self.sl_opacity.setValue(100)
        self.sl_opacity.valueChanged.connect(self._opacity_selected)
        g.addWidget(self.sl_opacity, 2, 1)

        tip = self.tr("Size of the selected overlays (10 to 400%), text and the Technical Card "
                      "included; new image overlays start at this size.")
        self.sl_scale.setToolTip(tip); g.itemAtPosition(1, 0).widget().setToolTip(tip)
        tip = self.tr("How see-through the selected overlays are: 0 = invisible, "
                      "100 = solid. New overlays start at this value.")
        self.sl_opacity.setToolTip(tip); g.itemAtPosition(2, 0).widget().setToolTip(tip)

        lbl_canvas = QLabel(self.tr(
            "On the image: drag an overlay to move it (text: drag its edge; click inside to "
            "type). Drag the blue dot to resize and rotate. Right-click an overlay to snap it to "
            "a corner, an edge or the center. Drag empty space to pan; Use the mouse wheel to zoom."))
        lbl_canvas.setWordWrap(True)
        soft_text(lbl_canvas)
        g.addWidget(lbl_canvas, 3, 0, 1, 2)

        # ---- Bounding boxes ------------------------------------------------
        grp_box = QGroupBox(self.tr("Bounding Box Style"))
        self.grp_bbox = grp_box
        gb = QGridLayout(grp_box)

        self.cb_draw = QCheckBox(self.tr("Draw Bounding Box"))
        self.cb_draw.setChecked(True)
        self.cb_draw.stateChanged.connect(self._toggle_boxes)
        gb.addWidget(self.cb_draw, 0, 0, 1, 2)

        self.b_color = QPushButton(self.tr("Color…"))
        self.b_color.clicked.connect(self._pick_box_color)
        self.sl_thick = QSlider(Qt.Orientation.Horizontal)
        self.sl_thick.setRange(1, 10)
        self.sl_thick.setValue(2)
        self.sl_thick.valueChanged.connect(self._update_box_pen)
        self.cmb_style = QComboBox()
        self.cmb_style.addItems(["Solid", "Dash", "Dot", "DashDot", "DashDotDot"])
        self.cmb_style.currentIndexChanged.connect(self._update_box_pen)

        gb.addWidget(self.b_color, 1, 0, 1, 2)
        gb.addWidget(QLabel(self.tr("Thickness")), 2, 0)
        gb.addWidget(self.sl_thick, 2, 1)
        gb.addWidget(QLabel(self.tr("Style")), 3, 0)
        gb.addWidget(self.cmb_style, 3, 1)

        self.cb_draw.setToolTip(self.tr(
            "Draw a frame around each image overlay. While on, Affix Inserts burns the frames into "
            "the image too; turn it off for a clean result."))
        self.b_color.setToolTip(self.tr("Color of the frames around image overlays."))
        tip = self.tr("Frame line width in pixels (1 to 10).")
        self.sl_thick.setToolTip(tip); gb.itemAtPosition(2, 0).widget().setToolTip(tip)
        tip = self.tr("Line style of the frames.")
        self.cmb_style.setToolTip(tip); gb.itemAtPosition(3, 0).widget().setToolTip(tip)

        # ---- Callout inset -------------------------------------------------
        self._build_callout_group()

        self._create_insert_draw_mode = False
        self._create_insert_drag_start_scene = None
        self._create_insert_preview_rect_item = None
        self._create_insert_make_callout = False
        # ---- Snap with margins --------------------------------------------
        snap_grp = QGroupBox(self.tr("Send to Position"))
        self.grp_position = snap_grp
        sg = QGridLayout(snap_grp)

        sg.addWidget(QLabel(self.tr("Margin X (px)")), 0, 0)
        self.sp_margin_x = QSpinBox()
        self.sp_margin_x.setRange(0, 5000)
        self.sp_margin_x.setValue(20)
        sg.addWidget(self.sp_margin_x, 0, 1)

        sg.addWidget(QLabel(self.tr("Margin Y (px)")), 0, 2)
        self.sp_margin_y = QSpinBox()
        self.sp_margin_y.setRange(0, 5000)
        self.sp_margin_y.setValue(20)
        sg.addWidget(self.sp_margin_y, 0, 3)

        tip = self.tr("Distance from the left or right edge, in image pixels, for the position "
                      "buttons below.")
        self.sp_margin_x.setToolTip(tip); sg.itemAtPosition(0, 0).widget().setToolTip(tip)
        tip = self.tr("Distance from the top or bottom edge, in image pixels, for the position "
                      "buttons below.")
        self.sp_margin_y.setToolTip(tip); sg.itemAtPosition(0, 2).widget().setToolTip(tip)
        send_tip = self.tr("Move the selected overlays here, kept Margin X and Margin Y in from "
                           "the edges. Several selected overlays move together and keep their "
                           "layout. Right-clicking an overlay on the image offers the same "
                           "positions.")

        def s(key, label):
            btn = QPushButton(label)
            btn.setMinimumWidth(105)
            btn.setToolTip(send_tip)
            btn.clicked.connect(lambda _, k=key: self._send_selected(k))
            return btn

        sg.addWidget(s("top_left", self.tr("Top Left")), 1, 0)
        sg.addWidget(s("top_center", self.tr("Top Center")), 1, 1)
        sg.addWidget(s("top_right", self.tr("Top Right")), 1, 2)
        sg.addWidget(s("middle_left", self.tr("Middle Left")), 2, 0)
        sg.addWidget(s("center", self.tr("Center")), 2, 1)
        sg.addWidget(s("middle_right", self.tr("Middle Right")), 2, 2)
        sg.addWidget(s("bottom_left", self.tr("Bottom Left")), 3, 0)
        sg.addWidget(s("bottom_center", self.tr("Bottom Center")), 3, 1)
        sg.addWidget(s("bottom_right", self.tr("Bottom Right")), 3, 2)

        # ---- Align ---------------------------------------------------------
        align_grp = QGroupBox(self.tr("Align"))
        self.grp_align = align_grp
        alg = QGridLayout(align_grp)
        align_tip = self.tr("Line up the selected overlays with each other, by the boxes drawn "
                            "around them when selected. Select two or more: Ctrl+click adds an "
                            "overlay to the selection.")
        self._align_buttons = []

        def a(key, label, r, c):
            btn = QPushButton(label)
            btn.setMinimumWidth(105)
            btn.setToolTip(align_tip)
            btn.setEnabled(False)               # until two or more are selected
            btn.clicked.connect(lambda _, k=key: self._align_selected(k))
            alg.addWidget(btn, r, c)
            self._align_buttons.append(btn)

        a("left", self.tr("Align Left"), 0, 0)
        a("hcenter", self.tr("Align Center"), 0, 1)
        a("right", self.tr("Align Right"), 0, 2)
        a("top", self.tr("Align Top"), 1, 0)
        a("vcenter", self.tr("Align Middle"), 1, 1)
        a("bottom", self.tr("Align Bottom"), 1, 2)

        self.box_position = QWidget()
        pv = QVBoxLayout(self.box_position)
        pv.setContentsMargins(0, 0, 0, 0)
        pv.addWidget(snap_grp)
        pv.addWidget(align_grp)

        # ---- Apply / Clear -------------------------------------------------
        apply_grp = QGroupBox(self.tr("Apply / Clear"))
        self.grp_apply = apply_grp
        ag = QHBoxLayout(apply_grp)

        b_affix = QPushButton(self.tr("Affix Inserts"))
        b_affix.setToolTip(self.tr(
            "Burn every overlay into the image as one undoable step; until then the image is "
            "unchanged. Frames are included while Draw Bounding Box is on. Overlays past the "
            "edge enlarge the image."))
        b_affix.clicked.connect(self._affix_inserts)
        self.btn_reset = make_reset_button(self)
        self.btn_reset.clicked.connect(self._reset_to_factory)
        b_clear_sel = QPushButton(self.tr("Clear Selected"))
        b_clear_sel.setToolTip(self.tr(
            "Remove the selected image and text overlays and their callouts. The image is not "
            "changed."))
        b_clear_sel.clicked.connect(self._clear_selected)
        b_clear = QPushButton(self.tr("Clear All"))
        b_clear.setToolTip(self.tr(
            "Remove every image and text overlay and callout. The Technical Card stays; turn it "
            "off with Enable Tech Card."))
        b_clear.clicked.connect(self._clear_inserts)

        ag.addWidget(b_affix)
        ag.addWidget(self.btn_reset)
        ag.addWidget(b_clear_sel)
        ag.addWidget(b_clear)
        ag.addStretch(1)

        # ---- Collapsible section wrapper ----------------------------------
        def add_sec(key: str, title: str, widget: QWidget, expanded: bool = True):
            sec = CollapsibleSection(title, widget, self, expanded=expanded)
            self._collapsible_sections[key] = sec
            col.addWidget(sec)


        add_sec("load", self.tr("Load / Add"), self.grp_load, True)
        add_sec("text", self.tr("Text"), self.grp_text, False)
        add_sec("tech", self.tr("Technical Card"), self.grp_tech_card, False)
        add_sec("transform", self.tr("Transform"), self.grp_transform, True)
        add_sec("bbox", self.tr("Bounding Box Style"), self.grp_bbox, False)
        add_sec("callout", self.tr("Inset Callout"), self.grp_callout, True)
        add_sec("position", self.tr("Position / Align"), self.box_position, False)
        add_sec("apply", self.tr("Apply / Clear"), self.grp_apply, True)
        col.addStretch(1)
        # Grip + help: their own row at the bottom of the controls column
        from setiastro.saspro.shortcuts import ShortcutGrip
        self.btn_doc_help = make_help_button("signature_insert", self)
        grip_row = QHBoxLayout()
        grip_row.setContentsMargins(0, 0, 0, 0)
        grip_row.addWidget(ShortcutGrip("signature_insert", self))
        grip_row.addStretch(1)
        grip_row.addWidget(self.btn_doc_help)
        col.addLayout(grip_row)

        left = QWidget()
        left.setLayout(col)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setMinimumWidth(280)
        scroll.setWidget(left)

        # ------------------------------------------------------------------
        # Splitter
        # ------------------------------------------------------------------
        from PyQt6.QtWidgets import QSplitter
        self.main_splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.main_splitter.setChildrenCollapsible(False)
        self.main_splitter.addWidget(scroll)
        self.main_splitter.addWidget(self.view)
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setSizes([360, 900])

        # Persist splitter position
        try:
            state = self.settings.value(self._k("layout/main_splitter"), None, type=QByteArray)
            if state:
                self.main_splitter.restoreState(state)
        except Exception:
            pass

        self.main_splitter.splitterMoved.connect(lambda *_: self._save_persistent_ui())

        root.addWidget(self.main_splitter, 1)

        # Callout drag capture
        self.view.viewport().installEventFilter(self)
        self.view.setToolTip(self.tr(
            "Drag an overlay to move it, or empty space to pan. Blue dot: resize and rotate. "
            "Right-click an overlay: snap to a position. Mouse wheel: zoom."))

        self.zoom_bar = PreviewZoomBar.under(
            self,
            self.view.viewport(),
            actual=lambda: self.view.set_zoom(1.0),
            zoom_out=self.view.zoom_out,
            zoom_in=self.view.zoom_in,
            fit=self.view.fit_to_view,
            scale=lambda: abs(self.view.transform().m11()),
        )

    def _begin_create_insert_from_current(self):
        mb = QMessageBox(self)
        mb.setWindowTitle(self.tr("Create Insert from Current"))
        mb.setText(self.tr("Also create this as a callout inset?"))
        mb.setInformativeText(
            self.tr("If yes, the drawn source region will also become the callout source box "
            "and connector lines will use the current callout settings.")
        )
        yes_btn = mb.addButton(self.tr("Yes, make callout"), QMessageBox.ButtonRole.YesRole)
        no_btn = mb.addButton(self.tr("No, just create insert"), QMessageBox.ButtonRole.NoRole)
        cancel_btn = mb.addButton(QMessageBox.StandardButton.Cancel)
        mb.setDefaultButton(no_btn)
        mb.exec()

        clicked = mb.clickedButton()
        if clicked is cancel_btn:
            return

        self._create_insert_make_callout = (clicked is yes_btn)

        # Deselect existing items so the new insert becomes the selected target
        for it in self.scene.selectedItems():
            it.setSelected(False)

        self._create_insert_draw_mode = True
        self._create_insert_drag_start_scene = None

        # Make sure callout source-draw mode is not also active
        self._callout_draw_mode = False

        if self._create_insert_make_callout:
            msg = self.tr("Drag a box on the image around the area to copy into a new 3× callout "
                          "insert. Right-click to cancel.")
        else:
            msg = self.tr("Drag a box on the image around the area to copy into a new 3× insert. "
                          "Right-click to cancel.")
        self.lbl_callout_status.setText(msg)

        self.view.setCursor(Qt.CursorShape.CrossCursor)
        point_at(self.view, msg)

    def _start_create_insert_preview_rect(self, scene_pos: QPointF):
        if self._create_insert_preview_rect_item is None:
            pen = QPen(QColor("cyan"), 2, Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            self._create_insert_preview_rect_item = QGraphicsRectItem()
            self._create_insert_preview_rect_item.setPen(pen)
            self._create_insert_preview_rect_item.setBrush(QBrush(Qt.BrushStyle.NoBrush))
            self._create_insert_preview_rect_item.setZValue(10001)
            self._create_insert_preview_rect_item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            self.scene.addItem(self._create_insert_preview_rect_item)

        self._create_insert_preview_rect_item.setRect(QRectF(scene_pos, scene_pos))

    def _update_create_insert_preview_rect(self, p1: QPointF, p2: QPointF):
        if self._create_insert_preview_rect_item is not None:
            self._create_insert_preview_rect_item.setRect(QRectF(p1, p2).normalized())

    def _finish_create_insert_from_current(self, rect: QRectF):
        self._create_insert_draw_mode = False
        self._create_insert_drag_start_scene = None
        self.view.unsetCursor()

        if self._create_insert_preview_rect_item is not None:
            try:
                self.scene.removeItem(self._create_insert_preview_rect_item)
            except Exception:
                pass
            self._create_insert_preview_rect_item = None

        if rect.width() < 4 or rect.height() < 4:
            self.lbl_callout_status.setText(self.tr(
                "That box was too small. Click Create Insert from Current… and drag a bigger box "
                "on the image."))
            self._create_insert_make_callout = False
            return

        try:
            pm = self._create_insert_pixmap_from_scene_rect(rect, upscale=3)
        except Exception as e:
            self._create_insert_make_callout = False
            QMessageBox.warning(self, self.tr("Create Insert from Current"), str(e))
            return

        if pm is None or pm.isNull():
            self._create_insert_make_callout = False
            QMessageBox.warning(self, self.tr("Create Insert from Current"), self.tr("Could not create insert from selected region."))
            return

        self._add_insert(pm)

        # _add_insert() selects the new insert, so grab it now
        insert_item = self._selected_insert_for_callout()

        if self._create_insert_make_callout and insert_item is not None:
            try:
                self._set_insert_callout_source_rect(insert_item, QRectF(rect))
                self.lbl_callout_status.setText(
                    self.tr("Created 3× insert and attached the source region as a callout inset.")
                )
            except Exception as e:
                self.lbl_callout_status.setText(
                    self.tr("Created 3× insert, but failed to attach callout source region.")
                )
                QMessageBox.warning(self, self.tr("Create Insert from Current"), self.tr("Insert created, but callout setup failed:\n{0}").format(e))
        else:
            self.lbl_callout_status.setText(self.tr("Created insert from current image region at 3×."))

        self._create_insert_make_callout = False

    def _create_insert_pixmap_from_scene_rect(self, scene_rect: QRectF, upscale: int = 3) -> QPixmap:
        """
        Extract a region from the current base image using scene coordinates,
        upscale it by 3x, and return it as a QPixmap.
        """
        base = next(
            (i for i in self.scene.items() if isinstance(i, QGraphicsPixmapItem) and i.zValue() == 0),
            None
        )
        if base is None:
            raise RuntimeError("No base image found.")

        local_poly = base.mapFromScene(scene_rect)
        local_rect = local_poly.boundingRect().normalized()

        src_pm = base.pixmap()
        if src_pm.isNull():
            raise RuntimeError("Base pixmap is invalid.")

        pm_rect = src_pm.rect()

        x0 = max(0, int(math.floor(local_rect.left())))
        y0 = max(0, int(math.floor(local_rect.top())))
        x1 = min(pm_rect.width(), int(math.ceil(local_rect.right())))
        y1 = min(pm_rect.height(), int(math.ceil(local_rect.bottom())))

        w = max(0, x1 - x0)
        h = max(0, y1 - y0)
        if w < 2 or h < 2:
            raise RuntimeError("Selected region is outside the image or too small.")

        cropped = src_pm.copy(QRect(x0, y0, w, h))
        if cropped.isNull():
            raise RuntimeError("Could not crop selected region.")

        up_w = max(1, w * 3)
        up_h = max(1, h * 3)

        upscaled = cropped.scaled(
            up_w,
            up_h,
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        return upscaled

    def _build_callout_group(self):
        self.grp_callout = QGroupBox(self.tr("Inset Callout"))
        lay = QVBoxLayout(self.grp_callout)

        form = QFormLayout()
        self.chk_callout_enable = QCheckBox(self.tr("Enable source callout"))
        self.chk_callout_enable.setChecked(True)

        self.chk_callout_show_box = QCheckBox(self.tr("Show source box"))
        self.chk_callout_show_box.setChecked(True)

        self.chk_callout_show_lines = QCheckBox(self.tr("Show connector lines"))
        self.chk_callout_show_lines.setChecked(True)

        self.cmb_callout_mode = QComboBox()
        self.cmb_callout_mode.addItem(self.tr("Auto"), userData="auto")
        self.cmb_callout_mode.addItem(self.tr("Left → Right"), userData="lr")
        self.cmb_callout_mode.addItem(self.tr("Right → Left"), userData="rl")
        self.cmb_callout_mode.addItem(self.tr("Top → Bottom"), userData="tb")
        self.cmb_callout_mode.addItem(self.tr("Bottom → Top"), userData="bt")

        self.sp_callout_width = QSpinBox()
        self.sp_callout_width.setRange(1, 20)
        self.sp_callout_width.setValue(2)

        form.addRow(self.chk_callout_enable)
        form.addRow(self.chk_callout_show_box)
        form.addRow(self.chk_callout_show_lines)
        form.addRow(self.tr("Connector mode:"), self.cmb_callout_mode)
        form.addRow(self.tr("Line width:"), self.sp_callout_width)
        lay.addLayout(form)

        self.chk_callout_enable.setToolTip(self.tr(
            "Show every callout: a box around the source region and lines to its overlay. Hidden "
            "callouts are left out of Affix Inserts."))
        self.chk_callout_show_box.setToolTip(self.tr("Draw the box around each callout's source region."))
        self.chk_callout_show_lines.setToolTip(self.tr(
            "Draw the two lines that join each source region to its overlay."))
        tip = self.tr("Which sides the lines join. Auto picks them from where the overlay sits; "
                      "Left → Right joins the source's right side to the overlay's left side, "
                      "and so on.")
        self.cmb_callout_mode.setToolTip(tip)
        form.labelForField(self.cmb_callout_mode).setToolTip(tip)
        tip = self.tr("Width of the callout boxes and lines, in pixels.")
        self.sp_callout_width.setToolTip(tip)
        form.labelForField(self.sp_callout_width).setToolTip(tip)

        row = QHBoxLayout()
        self.btn_callout_color = QPushButton(self.tr("Line / Box Color…"))
        self.btn_set_source_region = QPushButton(self.tr("Set Source Region"))
        self.btn_clear_source_region = QPushButton(self.tr("Clear Source Region"))
        row.addWidget(self.btn_callout_color)
        row.addWidget(self.btn_set_source_region)
        row.addWidget(self.btn_clear_source_region)
        lay.addLayout(row)
        self.btn_callout_color.setToolTip(self.tr("Color of every callout box and line."))
        self.btn_set_source_region.setToolTip(self.tr(
            "With an image overlay selected, click this, then drag a box on the image around the "
            "area the overlay shows. Right-click cancels."))
        self.btn_clear_source_region.setToolTip(self.tr(
            "Remove the callout from the selected image overlay. The overlay stays."))

        self.lbl_callout_status = QLabel(self.tr(
            "To show where an image overlay comes from: click the overlay on the image, click "
            "“Set Source Region”, then drag a box on the image."))
        self.lbl_callout_status.setWordWrap(True)
        lay.addWidget(self.lbl_callout_status)

        self.btn_callout_color.clicked.connect(self._choose_callout_color)
        self.btn_set_source_region.clicked.connect(self._begin_set_source_region_mode)
        self.btn_clear_source_region.clicked.connect(self._clear_selected_insert_callout)

        self.chk_callout_enable.toggled.connect(self._refresh_selected_insert_callout)
        self.chk_callout_show_box.toggled.connect(self._refresh_selected_insert_callout)
        self.chk_callout_show_lines.toggled.connect(self._refresh_selected_insert_callout)
        self.cmb_callout_mode.currentIndexChanged.connect(self._refresh_selected_insert_callout)
        self.sp_callout_width.valueChanged.connect(self._refresh_selected_insert_callout)

    def _choose_callout_color(self):
        c = QColorDialog.getColor(self._callout_color, self, self.tr("Choose Callout Color"))
        if not c.isValid():
            return
        self._callout_color = c
        self._refresh_all_callouts()

    def _selected_insert_for_callout(self):
        for it in self.scene.selectedItems():
            if isinstance(it, QGraphicsPixmapItem) and it in self.inserts:
                return it
        return None

    def _begin_set_source_region_mode(self):
        insert_item = self._selected_insert_for_callout()
        if insert_item is None and len(self.inserts) == 1:
            # Only one image overlay: it is the one meant, select it and go on.
            self.scene.clearSelection()
            self.inserts[0].setSelected(True)
            insert_item = self._selected_insert_for_callout()
        if insert_item is None:
            if not self.inserts:
                msg = self.tr("Add an image overlay first with one of these buttons, then click "
                              "Set Source Region.")
                self.lbl_callout_status.setText(msg)
                self._collapsible_sections["load"].setExpanded(True)
                point_at(self.grp_load, msg)
            else:
                msg = self.tr("Click the image overlay this callout belongs to, on the image, "
                              "then click Set Source Region again.")
                self.lbl_callout_status.setText(msg)
                point_at(self.view, msg)
            return

        self._callout_draw_mode = True
        self._callout_drag_start_scene = None
        msg = self.tr("Drag a box on the image around the area the overlay shows. Right-click to cancel.")
        self.lbl_callout_status.setText(msg)
        self.view.setCursor(Qt.CursorShape.CrossCursor)
        point_at(self.view, msg)

    def _start_callout_preview_rect(self, scene_pos: QPointF):
        if self._callout_preview_rect_item is None:
            pen = QPen(self._callout_color, max(1, self.sp_callout_width.value()))
            pen.setCosmetic(True)
            self._callout_preview_rect_item = QGraphicsRectItem()
            self._callout_preview_rect_item.setPen(pen)
            self._callout_preview_rect_item.setBrush(QBrush(Qt.BrushStyle.NoBrush))
            self._callout_preview_rect_item.setZValue(10000)
            self._callout_preview_rect_item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            self.scene.addItem(self._callout_preview_rect_item)

        self._callout_preview_rect_item.setRect(QRectF(scene_pos, scene_pos))

    def _update_callout_preview_rect(self, p1: QPointF, p2: QPointF):
        if self._callout_preview_rect_item is not None:
            self._callout_preview_rect_item.setRect(QRectF(p1, p2).normalized())

    def _finish_set_source_region(self, rect: QRectF):
        self._callout_draw_mode = False
        self._callout_drag_start_scene = None
        self.view.unsetCursor()

        if self._callout_preview_rect_item is not None:
            try:
                self.scene.removeItem(self._callout_preview_rect_item)
            except Exception:
                pass
            self._callout_preview_rect_item = None

        if rect.width() < 4 or rect.height() < 4:
            self.lbl_callout_status.setText(self.tr(
                "That box was too small. Click Set Source Region and drag a bigger box on the image."))
            return

        insert_item = self._selected_insert_for_callout()
        if insert_item is None:
            self.lbl_callout_status.setText(self.tr("No insert selected."))
            return

        self._set_insert_callout_source_rect(insert_item, rect)
        self.lbl_callout_status.setText(
            self.tr("Source region set: {0}, {1}, "
            "{2} × {3}").format(int(rect.x()), int(rect.y()), int(rect.width()), int(rect.height()))
        )

    def _set_insert_callout_source_rect(self, insert_item, source_rect: QRectF):
        entry = self._callout_items_by_insert.get(insert_item)
        if entry is None:
            entry = {
                "source_rect": QRectF(source_rect),
                "rect_item": None,
                "line1": None,
                "line2": None,
            }
            self._callout_items_by_insert[insert_item] = entry
        else:
            entry["source_rect"] = QRectF(source_rect)

        self._ensure_insert_callout_scene_items(insert_item)
        self._update_insert_callout_graphics(insert_item)

    def _ensure_insert_callout_scene_items(self, insert_item):
        entry = self._callout_items_by_insert[insert_item]

        if entry["rect_item"] is None:
            entry["rect_item"] = QGraphicsRectItem()
            entry["rect_item"].setZValue(8999)
            entry["rect_item"].setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            entry["rect_item"]._is_callout_item = True
            self.scene.addItem(entry["rect_item"])

        if entry["line1"] is None:
            entry["line1"] = QGraphicsLineItem()
            entry["line1"].setZValue(8998)
            entry["line1"].setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            entry["line1"]._is_callout_item = True
            self.scene.addItem(entry["line1"])

        if entry["line2"] is None:
            entry["line2"] = QGraphicsLineItem()
            entry["line2"].setZValue(8998)
            entry["line2"].setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            entry["line2"]._is_callout_item = True
            self.scene.addItem(entry["line2"])

    def _connector_pair_points(self, source_rect: QRectF, insert_rect: QRectF, mode: str):
        s_tl = source_rect.topLeft()
        s_tr = source_rect.topRight()
        s_bl = source_rect.bottomLeft()
        s_br = source_rect.bottomRight()

        i_tl = insert_rect.topLeft()
        i_tr = insert_rect.topRight()
        i_bl = insert_rect.bottomLeft()
        i_br = insert_rect.bottomRight()

        if mode == "lr":
            return (s_tr, i_tl), (s_br, i_bl)
        if mode == "rl":
            return (s_tl, i_tr), (s_bl, i_br)
        if mode == "tb":
            return (s_bl, i_tl), (s_br, i_tr)
        if mode == "bt":
            return (s_tl, i_bl), (s_tr, i_br)

        sc = source_rect.center()
        ic = insert_rect.center()
        dx = ic.x() - sc.x()
        dy = ic.y() - sc.y()

        if abs(dx) >= abs(dy):
            if dx >= 0:
                return (s_tr, i_tl), (s_br, i_bl)
            else:
                return (s_tl, i_tr), (s_bl, i_br)
        else:
            if dy >= 0:
                return (s_bl, i_tl), (s_br, i_tr)
            else:
                return (s_tl, i_bl), (s_tr, i_br)

    def _update_insert_callout_graphics(self, insert_item):
        entry = self._callout_items_by_insert.get(insert_item)
        if not entry:
            return

        enabled = self.chk_callout_enable.isChecked()
        show_box = self.chk_callout_show_box.isChecked()
        show_lines = self.chk_callout_show_lines.isChecked()
        mode = self.cmb_callout_mode.currentData() or "auto"

        pen = QPen(self._callout_color, max(1, self.sp_callout_width.value()))
        pen.setCosmetic(True)

        source_rect = QRectF(entry["source_rect"])
        insert_rect = insert_item.sceneBoundingRect()

        rect_item = entry["rect_item"]
        line1 = entry["line1"]
        line2 = entry["line2"]

        rect_item.setPen(pen)
        rect_item.setBrush(QBrush(Qt.BrushStyle.NoBrush))
        rect_item.setRect(source_rect)

        (p1a, p1b), (p2a, p2b) = self._connector_pair_points(source_rect, insert_rect, mode)
        line1.setPen(pen)
        line2.setPen(pen)
        line1.setLine(p1a.x(), p1a.y(), p1b.x(), p1b.y())
        line2.setLine(p2a.x(), p2a.y(), p2b.x(), p2b.y())

        rect_item.setVisible(enabled and show_box)
        line1.setVisible(enabled and show_lines)
        line2.setVisible(enabled and show_lines)

    def _refresh_selected_insert_callout(self):
        insert_item = self._selected_insert_for_callout()
        if insert_item is not None:
            self._update_insert_callout_graphics(insert_item)

    def _refresh_all_callouts(self):
        for insert_item in list(self._callout_items_by_insert.keys()):
            try:
                self._update_insert_callout_graphics(insert_item)
            except RuntimeError:
                pass

    def _clear_callout_for_item(self, insert_item):
        entry = self._callout_items_by_insert.pop(insert_item, None)
        if not entry:
            return

        for key in ("rect_item", "line1", "line2"):
            it = entry.get(key)
            if it is not None:
                try:
                    self.scene.removeItem(it)
                except Exception:
                    pass

    def _clear_selected_insert_callout(self):
        insert_item = self._selected_insert_for_callout()
        if insert_item is None:
            msg = self.tr("Click the image overlay whose callout you want to remove, on the "
                          "image, then click Clear Source Region again.")
            self.lbl_callout_status.setText(msg)
            point_at(self.view, msg)
            return

        self._clear_callout_for_item(insert_item)
        self.lbl_callout_status.setText(self.tr("Source region cleared."))

    def _k(self, key: str) -> str:
        return f"{self._persist_prefix}/{key}"

    def _load_persistent_ui(self):
        s = self.settings

        # ---- Text controls ----
        font_family = s.value(self._k("text/font_family"), "", type=str)
        if font_family:
            try:
                self.font_box.setCurrentFont(QFont(font_family))
            except Exception:
                pass

        self.font_size.setValue(int(s.value(self._k("text/font_size"), self.font_size.value(), type=int)))
        self.chk_bold.setChecked(bool(s.value(self._k("text/bold"), self.chk_bold.isChecked(), type=bool)))
        self.chk_italic.setChecked(bool(s.value(self._k("text/italic"), self.chk_italic.isChecked(), type=bool)))
        self.outline_w.setValue(int(s.value(self._k("text/outline_w"), self.outline_w.value(), type=int)))
        self.line_spacing.setValue(int(s.value(self._k("text/line_spacing"), self.line_spacing.value(), type=int)))

        # Persist your last-picked colors (also used by tech card)
        self._text_fill_color = _rgba_to_qcolor(
            s.value(self._k("text/fill_rgba"), _qcolor_to_rgba(QColor("white")), type=str),
            QColor("white")
        )
        self._text_outline_color = _rgba_to_qcolor(
            s.value(self._k("text/outline_rgba"), _qcolor_to_rgba(QColor("black")), type=str),
            QColor("black")
        )

        # ---- Transform controls ----
        self.sl_scale.setValue(int(s.value(self._k("xform/scale"), self.sl_scale.value(), type=int)))
        self.sl_opacity.setValue(int(s.value(self._k("xform/opacity"), self.sl_opacity.value(), type=int)))

        # ---- Bounding box controls ----
        self.cb_draw.setChecked(bool(s.value(self._k("bbox/enabled"), self.cb_draw.isChecked(), type=bool)))
        self.sl_thick.setValue(int(s.value(self._k("bbox/thickness"), self.sl_thick.value(), type=int)))
        self.cmb_style.setCurrentText(str(s.value(self._k("bbox/style"), self.cmb_style.currentText(), type=str)))

        self.bounding_box_pen.setColor(
            _rgba_to_qcolor(
                s.value(self._k("bbox/color_rgba"), _qcolor_to_rgba(self.bounding_box_pen.color()), type=str),
                self.bounding_box_pen.color()
            )
        )
        # apply the pen based on restored thickness/style
        self._update_box_pen()

        # ---- Snap margins ----
        self.sp_margin_x.setValue(int(s.value(self._k("snap/margin_x"), self.sp_margin_x.value(), type=int)))
        self.sp_margin_y.setValue(int(s.value(self._k("snap/margin_y"), self.sp_margin_y.value(), type=int)))

        # ---- Tech card controls/state ----
        self.cb_tech.setChecked(bool(s.value(self._k("tech/enabled"), self.cb_tech.isChecked(), type=bool)))
        self.cb_tech_hide_empty.setChecked(bool(s.value(self._k("tech/hide_empty"), self.cb_tech_hide_empty.isChecked(), type=bool)))
        self.sp_tech_padding.setValue(int(s.value(self._k("tech/padding"), self.sp_tech_padding.value(), type=int)))
        self.sl_tech_bg_opacity.setValue(int(s.value(self._k("tech/bg_opacity"), self.sl_tech_bg_opacity.value(), type=int)))
        self.cb_tech_border.setChecked(bool(s.value(self._k("tech/border_enabled"), self.cb_tech_border.isChecked(), type=bool)))
        self.sp_tech_border_w.setValue(int(s.value(self._k("tech/border_w"), self.sp_tech_border_w.value(), type=int)))
        self.cmb_tech_border_style.setCurrentText(str(s.value(self._k("tech/border_style"), self.cmb_tech_border_style.currentText(), type=str)))

        self.tech_bg_color = _rgba_to_qcolor(
            s.value(self._k("tech/bg_rgba"), _qcolor_to_rgba(self.tech_bg_color), type=str),
            self.tech_bg_color
        )
        self.tech_border_color = _rgba_to_qcolor(
            s.value(self._k("tech/border_rgba"), _qcolor_to_rgba(self.tech_border_color), type=str),
            self.tech_border_color
        )
        self.tech_text_fill = _rgba_to_qcolor(
            s.value(self._k("tech/text_fill_rgba"), _qcolor_to_rgba(self.tech_text_fill), type=str),
            self.tech_text_fill
        )
        self.tech_text_outline = _rgba_to_qcolor(
            s.value(self._k("tech/text_outline_rgba"), _qcolor_to_rgba(self.tech_text_outline), type=str),
            self.tech_text_outline
        )

        # Order/enabled lists
        self.tech_fields_order = list(s.value(self._k("tech/fields_order"), [], type=list) or [])
        self.tech_fields_enabled = set(s.value(self._k("tech/fields_enabled"), [], type=list) or [])

        # If tech fields were never saved, your existing _tech_init_catalog() will set defaults.
        # But if they WERE saved, we want to keep them.
        # _tech_init_catalog() is called in _update_base_image(); we just ensure our saved lists exist before then.

    def _save_persistent_ui(self):
        s = self.settings

        # ---- Text controls ----
        try:
            s.setValue(self._k("text/font_family"), self.font_box.currentFont().family())
        except Exception:
            pass
        s.setValue(self._k("text/font_size"), int(self.font_size.value()))
        s.setValue(self._k("text/bold"), bool(self.chk_bold.isChecked()))
        s.setValue(self._k("text/italic"), bool(self.chk_italic.isChecked()))
        s.setValue(self._k("text/outline_w"), int(self.outline_w.value()))
        s.setValue(self._k("text/line_spacing"), int(self.line_spacing.value()))

        # Save last-picked colors (we keep them in attributes)
        s.setValue(self._k("text/fill_rgba"), _qcolor_to_rgba(getattr(self, "_text_fill_color", QColor("white"))))
        s.setValue(self._k("text/outline_rgba"), _qcolor_to_rgba(getattr(self, "_text_outline_color", QColor("black"))))

        # ---- Transform controls ----
        s.setValue(self._k("xform/scale"), int(self.sl_scale.value()))
        s.setValue(self._k("xform/opacity"), int(self.sl_opacity.value()))

        # ---- Bounding box ----
        s.setValue(self._k("bbox/enabled"), bool(self.cb_draw.isChecked()))
        s.setValue(self._k("bbox/thickness"), int(self.sl_thick.value()))
        s.setValue(self._k("bbox/style"), str(self.cmb_style.currentText()))
        s.setValue(self._k("bbox/color_rgba"), _qcolor_to_rgba(self.bounding_box_pen.color()))

        # ---- Snap margins ----
        s.setValue(self._k("snap/margin_x"), int(self.sp_margin_x.value()))
        s.setValue(self._k("snap/margin_y"), int(self.sp_margin_y.value()))

        # ---- Tech card ----
        s.setValue(self._k("tech/enabled"), bool(self.cb_tech.isChecked()))
        s.setValue(self._k("tech/hide_empty"), bool(self.cb_tech_hide_empty.isChecked()))
        s.setValue(self._k("tech/padding"), int(self.sp_tech_padding.value()))
        s.setValue(self._k("tech/bg_opacity"), int(self.sl_tech_bg_opacity.value()))
        s.setValue(self._k("tech/border_enabled"), bool(self.cb_tech_border.isChecked()))
        s.setValue(self._k("tech/border_w"), int(self.sp_tech_border_w.value()))
        s.setValue(self._k("tech/border_style"), str(self.cmb_tech_border_style.currentText()))

        s.setValue(self._k("tech/bg_rgba"), _qcolor_to_rgba(self.tech_bg_color))
        s.setValue(self._k("tech/border_rgba"), _qcolor_to_rgba(self.tech_border_color))
        s.setValue(self._k("tech/text_fill_rgba"), _qcolor_to_rgba(self.tech_text_fill))
        s.setValue(self._k("tech/text_outline_rgba"), _qcolor_to_rgba(self.tech_text_outline))

        s.setValue(self._k("tech/fields_order"), list(self.tech_fields_order))
        s.setValue(self._k("tech/fields_enabled"), list(self.tech_fields_enabled))

        # ---- Splitter ----
        try:
            if hasattr(self, "main_splitter"):
                s.setValue(self._k("layout/main_splitter"), self.main_splitter.saveState())
        except Exception:
            pass

        try:
            s.sync()
        except Exception:
            pass

    def _wire_persistence_signals(self):
        # Save often; QSettings writes are cheap.
        def save():
            self._save_persistent_ui()

        # text controls
        self.font_box.currentFontChanged.connect(lambda *_: save())
        self.font_size.valueChanged.connect(lambda *_: save())
        self.chk_bold.stateChanged.connect(lambda *_: save())
        self.chk_italic.stateChanged.connect(lambda *_: save())
        self.outline_w.valueChanged.connect(lambda *_: save())
        self.line_spacing.valueChanged.connect(lambda *_: save())

        # transform controls
        self.sl_scale.valueChanged.connect(lambda *_: save())
        self.sl_opacity.valueChanged.connect(lambda *_: save())

        # bbox controls
        self.cb_draw.stateChanged.connect(lambda *_: save())
        self.sl_thick.valueChanged.connect(lambda *_: save())
        self.cmb_style.currentIndexChanged.connect(lambda *_: save())

        # margins
        self.sp_margin_x.valueChanged.connect(lambda *_: save())
        self.sp_margin_y.valueChanged.connect(lambda *_: save())

        # tech controls
        self.cb_tech.stateChanged.connect(lambda *_: save())
        self.cb_tech_hide_empty.stateChanged.connect(lambda *_: save())
        self.sp_tech_padding.valueChanged.connect(lambda *_: save())
        self.sl_tech_bg_opacity.valueChanged.connect(lambda *_: save())
        self.cb_tech_border.stateChanged.connect(lambda *_: save())
        self.sp_tech_border_w.valueChanged.connect(lambda *_: save())
        self.cmb_tech_border_style.currentIndexChanged.connect(lambda *_: save())


    def _tech_active_doc(self):
        dm = getattr(self, "doc_manager", None)
        if dm is not None:
            try:
                d = dm.get_active_document()
                if d is not None:
                    return d
            except Exception:
                pass
        return getattr(self, "doc", None) or getattr(self, "_doc", None)

    def _tech_pick_header_obj(self, doc):
        meta = getattr(doc, "metadata", None) or {}
        for key in ("wcs_header", "fits_header", "original_header", "header"):
            h = meta.get(key)
            if h is not None:
                return h
        return None

    def _tech_header_to_dict(self, hdr_obj) -> dict[str, str]:
        """
        Convert whatever header object DocManager stored into {KEY: VALUE_STR}.
        No disk IO. No astropy import.
        """
        if hdr_obj is None:
            return {}

        # dict-like
        items = getattr(hdr_obj, "items", None)
        if callable(items):
            try:
                return {str(k).strip(): str(v).strip() for k, v in hdr_obj.items()
                        if str(k).strip() and str(v).strip() and str(v).strip() != "None"}
            except Exception:
                pass

        # astropy Header-like: cards iterable with .keyword/.value
        cards = getattr(hdr_obj, "cards", None)
        if cards is not None:
            out = {}
            try:
                for c in cards:
                    k = getattr(c, "keyword", None)
                    v = getattr(c, "value", None)
                    if k is None or v is None:
                        continue
                    ks = str(k).strip()
                    vs = str(v).strip()
                    if ks and vs and vs != "None":
                        out[ks] = vs
                if out:
                    return out
            except Exception:
                pass

        # Header-like: keys()+get()
        keys = getattr(hdr_obj, "keys", None)
        getv = getattr(hdr_obj, "get", None)
        if callable(keys) and callable(getv):
            out = {}
            try:
                for k in hdr_obj.keys():
                    try:
                        v = hdr_obj.get(k)
                    except Exception:
                        continue
                    if v is None:
                        continue
                    ks = str(k).strip()
                    vs = str(v).strip()
                    if ks and vs and vs != "None":
                        out[ks] = vs
                return out
            except Exception:
                pass

        return {}


    def _tech_init_catalog(self):
        catalog = self._build_tech_field_catalog()
        keys = list(catalog.keys())
        self.cmb_tech_field.clear()
        self.cmb_tech_field.addItems(keys)

        # defaults: populate order + enabled if empty
        if not self.tech_fields_order:
            defaults = ["OBJECT","DATE-OBS","EXPTIME","FILTER","GAIN","OFFSET","INSTRUME","TELESCOP","FOCALLEN","XPIXSZ","BAYERPAT","Size","Bit Depth","Mono"]
            self.tech_fields_order = [k for k in defaults if k in catalog]
            self.tech_fields_enabled = set(self.tech_fields_order)

        self._tech_refresh_order_combo()

    def _tech_refresh_order_combo(self):
        self.cmb_tech_order.blockSignals(True)
        self.cmb_tech_order.clear()
        self.cmb_tech_order.addItems(self.tech_fields_order)
        self.cmb_tech_order.blockSignals(False)

    def _tech_toggle(self, state):
        enabled = bool(state)
        if enabled:
            self._tech_ensure_item()
            self._tech_rebuild()
        else:
            self._tech_remove_item()

    def _tech_ensure_item(self):
        # If references exist but underlying C++ objects were deleted, discard them
        try:
            if self.tech_card_item is not None:
                _ = self.tech_card_item.scene()
            if self.tech_card_text is not None:
                _ = self.tech_card_text.toPlainText()
        except RuntimeError:
            self.tech_card_item = None
            self.tech_card_text = None

        if self.tech_card_item is not None and self.tech_card_text is not None:
            return

        # Create a text item for the card (outlined)
        f = self._current_qfont()
        self.tech_card_text = OutlinedTextItem(
            "",
            f,
            self.tech_text_fill,
            self.tech_text_outline,
            outline_w=float(self.outline_w.value())
        )
        self.tech_card_text.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        self.tech_card_text.setZValue(1)

        self.tech_card_item = TechCardItem(self.tech_card_text)
        self.tech_card_item.setZValue(1)
        self.scene.addItem(self.tech_card_item)

        TransformHandle(self.tech_card_item, self.scene)

        self.tech_card_item.setSelected(True)
        self.send_insert_to_position(self.tech_card_item, "top_left")

    def _tech_remove_item(self):
        if self.tech_card_item is None:
            return
        # Remove handle tied to tech card
        for it in list(self.scene.items()):
            if isinstance(it, TransformHandle) and getattr(it, "parent_item", None) is self.tech_card_item:
                try: self.scene.removeItem(it)
                except Exception: pass

        try:
            self.scene.removeItem(self.tech_card_item)
        except Exception:
            pass

        self.tech_card_item = None
        self.tech_card_text = None

    def _tech_pick_bg(self):
        c = QColorDialog.getColor(self.tech_bg_color, self, self.tr("Tech Card Background"))
        if c.isValid():
            self.tech_bg_color = c
            self._tech_rebuild(live=True)
            self._save_persistent_ui()

    def _tech_pick_border(self):
        c = QColorDialog.getColor(self.tech_border_color, self, self.tr("Tech Card Border"))
        if c.isValid():
            self.tech_border_color = c
            self._tech_rebuild(live=True)
            self._save_persistent_ui()


    def _tech_add_field(self):
        k = self.cmb_tech_field.currentText().strip()
        if not k:
            return
        if k not in self.tech_fields_order:
            self.tech_fields_order.append(k)
        self.tech_fields_enabled.add(k)
        self._tech_refresh_order_combo()
        self._tech_rebuild(live=True)

    def _tech_remove_field(self):
        k = self.cmb_tech_order.currentText().strip()
        if not k:
            return
        if k in self.tech_fields_order:
            self.tech_fields_order.remove(k)
        self.tech_fields_enabled.discard(k)
        self._tech_refresh_order_combo()
        self._tech_rebuild(live=True)

    def _tech_move_field(self, delta: int):
        k = self.cmb_tech_order.currentText().strip()
        if not k or k not in self.tech_fields_order:
            return
        i = self.tech_fields_order.index(k)
        j = max(0, min(len(self.tech_fields_order) - 1, i + int(delta)))
        if i == j:
            return
        self.tech_fields_order.insert(j, self.tech_fields_order.pop(i))
        self._tech_refresh_order_combo()
        self.cmb_tech_order.setCurrentText(k)
        self._tech_rebuild(live=True)

    def _tech_reset_defaults(self):
        self.tech_fields_order = []
        self.tech_fields_enabled = set()
        self.tech_bg_color = QColor(0, 0, 0)
        self.tech_border_color = QColor("white")
        self.tech_text_fill = QColor("white")
        self.tech_text_outline = QColor("black")
        self.sp_tech_padding.setValue(16)
        self.sl_tech_bg_opacity.setValue(55)
        self.cb_tech_border.setChecked(True)
        self.sp_tech_border_w.setValue(2)
        self.cmb_tech_border_style.setCurrentText("Solid")
        self.cb_tech_hide_empty.setChecked(True)
        self._tech_init_catalog()
        self._tech_rebuild()

    def _reset_to_factory(self):
        """Every style and layout option back to its default: text style,
        transform defaults, bounding box, callout, margins and the tech card
        (including whether it is shown).

        The overlays already placed -- text, inserts, logos, callouts -- are
        the user's content. They are deselected first so the controls that
        act on the selection restyle none of them; only the global styles
        (bounding box, callout lines) redraw on them.
        """
        self.scene.clearSelection()
        self._text_fill_color = QColor("white")      # same fallbacks as _load_persistent_ui
        self._text_outline_color = QColor("black")
        self.bounding_box_pen.setColor(QColor(self._factory_box_color))
        self._callout_color = QColor(self._factory_callout_color)
        self.font_box.setCurrentFont(self._factory_font)
        restore_controls(self._factory)
        self._tech_reset_defaults()          # card colours + field list, then rebuild
        self._refresh_all_boxes()
        self._refresh_all_callouts()
        self._save_persistent_ui()           # the colours are not widgets: save them too

    def _tech_format_text(self) -> str:
        catalog = self._build_tech_field_catalog()
        hide_empty = self.cb_tech_hide_empty.isChecked()

        lines = []
        for k in self.tech_fields_order:
            if k not in self.tech_fields_enabled:
                continue
            v = str(catalog.get(k, "")).strip()
            if hide_empty and not v:
                continue
            # Friendly: strip full file path by default (optional)
            if k == "File" and v:
                try:
                    import os
                    v = os.path.basename(v)
                except Exception:
                    pass
            lines.append(f"{k}: {v}" if v else f"{k}:")

        return "\n".join(lines) if lines else "No fields selected."

    def _tech_border_pen(self) -> QPen:
        style_map = {
            "Solid": Qt.PenStyle.SolidLine,
            "Dash": Qt.PenStyle.DashLine,
            "Dot": Qt.PenStyle.DotLine,
            "DashDot": Qt.PenStyle.DashDotLine,
            "DashDotDot": Qt.PenStyle.DashDotDotLine
        }
        pen = QPen(self.tech_border_color, float(self.sp_tech_border_w.value()), style_map[self.cmb_tech_border_style.currentText()])
        pen.setCosmetic(True)
        return pen

    def _tech_rebuild(self, live: bool = False):
        if not self.cb_tech.isChecked():
            return
        self._tech_ensure_item()
        if self.tech_card_item is None or self.tech_card_text is None:
            return

        # Update text styling from the existing text controls (so UI stays consistent)
        f = self._current_qfont()
        self.tech_card_text.set_font(f)
        self.tech_card_text.set_fill(self.tech_text_fill)
        ow = float(self.outline_w.value())
        if ow > 0:
            self.tech_card_text.set_outline(self.tech_text_outline, ow)
        else:
            self.tech_card_text.set_outline(None, 0.0)

        # Update card style
        pad = int(self.sp_tech_padding.value())
        bg_op = float(self.sl_tech_bg_opacity.value()) / 100.0
        self.tech_card_item.set_padding(pad)
        self.tech_card_item.set_background(self.tech_bg_color, bg_op)

        border_on = self.cb_tech_border.isChecked() and self.sp_tech_border_w.value() > 0
        self.tech_card_item.set_border(border_on, self._tech_border_pen())

        # Update text content
        txt = self._tech_format_text()
        self.tech_card_item.set_text(txt)

        # Keep transform handle correct
        self._sync_handles()


    def _selected_text_items(self):
        return [it for it in self.scene.selectedItems() if isinstance(it, QGraphicsTextItem)]

    def _selected_pixmap_items(self):
        return [it for it in self.scene.selectedItems() if isinstance(it, QGraphicsPixmapItem)]

    def _add_text_item(self, text: str, font: QFont, color: QColor):
        ow = float(self.outline_w.value())
        oc = getattr(self, "_text_outline_color", QColor("black")) if ow > 0 else None
        ti = OutlinedTextItem(text, font, color, outline=oc, outline_w=ow)
        ti.set_line_spacing(self.line_spacing.value())
        # Not editable until double-clicked (OutlinedTextItem), so it drags from anywhere.
        ti.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        ti.setZValue(1)
        ti.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable, True)
        ti.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, True)
        ti.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsFocusable, True)
        ti.setFlag(QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges, True)
        ti.setTransformOriginPoint(ti.boundingRect().center())
        self.scene.addItem(ti)

        TransformHandle(ti, self.scene)
        self.text_inserts.append(ti)
        self._apply_current_controls_to_new_item(ti)
        ti.setSelected(True)
        return ti

    def _add_text_dialog(self):
        # wrapper to match your signal connect
        self._on_add_text()

    def _edit_selected_text(self):
        items = self._selected_text_items()
        if not items:
            return
        ti = items[0]
        existing = ti.toPlainText()
        txt, ok = QInputDialog.getMultiLineText(self, self.tr("Edit Text"), self.tr("Text:"), existing)
        if ok:
            ti.setPlainText(txt)

    def _apply_text_controls_to_selected(self):
        f = self._current_qfont()
        w = self.outline_w.value()
        for ti in self._selected_text_items():
            if isinstance(ti, OutlinedTextItem):
                ti.set_font(f)
                # only adjust outline width here; color comes from the outline color picker
                if w <= 0:
                    ti.set_outline(ti._outline, 0.0)
                else:
                    ti.set_outline(ti._outline or QColor("black"), float(w))
                ti.set_line_spacing(self.line_spacing.value())
            else:
                ti.setFont(f)

    def _pick_text_fill(self):
        c = QColorDialog.getColor(getattr(self, "_text_fill_color", QColor("white")), self, self.tr("Text Fill Color"))
        if not c.isValid():
            return
        self._text_fill_color = c
        for ti in self._selected_text_items():
            if isinstance(ti, OutlinedTextItem):
                ti.set_fill(c)
            else:
                ti.setDefaultTextColor(c)
        if self._tech_card_selected():
            # the card rebuilds its text from tech_text_fill; set that, or the
            # next Build / Update put the old color back
            self.tech_text_fill = QColor(c)
            self._tech_rebuild(live=True)
        self._save_persistent_ui()

    def _pick_text_outline(self):
        c = QColorDialog.getColor(getattr(self, "_text_outline_color", QColor("black")), self, self.tr("Text Outline Color"))
        if not c.isValid():
            return
        self._text_outline_color = c
        w = self.outline_w.value()
        for ti in self._selected_text_items():
            if isinstance(ti, OutlinedTextItem):
                ti.set_outline(c, float(w))
        if self._tech_card_selected():
            self.tech_text_outline = QColor(c)
            self._tech_rebuild(live=True)
        self._save_persistent_ui()

    def _tech_card_selected(self) -> bool:
        """The Technical Card (or the text inside it) is selected."""
        card = self.tech_card_item
        return card is not None and any(it is card for it in self._selected_overlays())


    def _clear_text_selection(self, ti: QGraphicsTextItem):
        try:
            cur = ti.textCursor()
        except RuntimeError:        # item deleted (close clears the scene)
            return
        if cur.hasSelection():
            cur.clearSelection()
            ti.setTextCursor(cur)

    def _remove_item_and_accessories(self, item: QGraphicsItem):
        # Remove callout linked to this insert
        if isinstance(item, QGraphicsPixmapItem) and item in self.inserts:
            self._clear_callout_for_item(item)

        # Remove child bounding box if present & tracked
        if isinstance(item, QGraphicsPixmapItem):
            for r in list(self.bounding_boxes):
                if r.parentItem() is item:
                    try:
                        self.scene.removeItem(r)
                    except Exception:
                        pass
                    self.bounding_boxes.remove(r)

        # Remove any TransformHandle bound to this item
        for it in list(self.scene.items()):
            if isinstance(it, TransformHandle) and getattr(it, "parent_item", None) is item:
                try:
                    self.scene.removeItem(it)
                except Exception:
                    pass

        if isinstance(item, QGraphicsPixmapItem) and item in self.inserts:
            self.inserts.remove(item)
        if isinstance(item, QGraphicsTextItem) and item in self.text_inserts:
            self.text_inserts.remove(item)

        try:
            self.scene.removeItem(item)
        except Exception:
            pass

    def _clear_selected(self):
        for it in list(self.scene.selectedItems()):
            if (isinstance(it, QGraphicsPixmapItem) and it in self.inserts) or isinstance(it, QGraphicsTextItem):
                self._remove_item_and_accessories(it)


    def _on_selection_changed(self):
        texts = self._selected_text_items()
        self.btn_edit_text.setEnabled(bool(texts))
        self._update_align_buttons()
        if texts:
            # Show the item's settings. Signals stay blocked: each control's change
            # applies ALL the controls to the selection, so syncing them one at a
            # time pushed the not-yet-synced ones (the previous item's outline,
            # line spacing) onto this item.
            ti = texts[0]
            f = ti.font()
            ps = f.pointSize() if f.pointSize() > 0 else 36
            ctrls = (self.font_box, self.font_size, self.chk_bold, self.chk_italic,
                     self.outline_w, self.line_spacing)
            for w in ctrls:
                w.blockSignals(True)
            try:
                self.font_box.setCurrentFont(f)
                self.font_size.setValue(int(ps))
                self.chk_bold.setChecked(f.bold())
                self.chk_italic.setChecked(f.italic())
                if isinstance(ti, OutlinedTextItem):
                    self.outline_w.setValue(int(round(ti._outline_w)))
                    self.line_spacing.setValue(int(ti._line_pct))
            finally:
                for w in ctrls:
                    w.blockSignals(False)

        # Mirror the selected item's actual scale/opacity back into the sliders so
        # the next drag doesn't snap it to a stale value (TransformHandle mutates
        # scale directly, behind the sliders' back).
        ovl = self._selected_overlays()
        tgt = ovl[0] if ovl else None
        if tgt is not None:
            for w, v in ((self.sl_scale, int(round(tgt.scale() * 100))),
                         (self.sl_opacity, int(round(tgt.opacity() * 100)))):
                w.blockSignals(True)
                w.setValue(max(w.minimum(), min(w.maximum(), v)))
                w.blockSignals(False)

        selected_set = set(texts)
        for it in self.text_inserts:
            if it not in selected_set:
                self._clear_text_selection(it)

        ins = self._selected_insert_for_callout()
        if ins is not None:
            if ins in self._callout_items_by_insert:
                self.lbl_callout_status.setText(self.tr("Selected insert has a source region."))
            else:
                self.lbl_callout_status.setText(self.tr("Selected insert has no source region yet."))


    def _current_qfont(self) -> QFont:
        f = self.font_box.currentFont()
        f.setPointSize(self.font_size.value())
        f.setBold(self.chk_bold.isChecked())
        f.setItalic(self.chk_italic.isChecked())
        return f

    def _apply_font_to_selection(self):
        f = self._current_qfont()
        for ti in self._selected_text_items():
            ti.setFont(f)

    def _apply_color_to_selection(self, color: QColor):
        for ti in self._selected_text_items():
            ti.setDefaultTextColor(color)

    def _on_add_text(self):
        txt, ok = QInputDialog.getMultiLineText(self, self.tr("Add Text"), self.tr("Enter text:"))
        if not ok or not txt.strip():
            return
        f = self._current_qfont()
        c = getattr(self, "_text_fill_color", QColor("white"))
        ti = self._add_text_item(txt, f, c)
        # drop it near center
        base = next((i for i in self.scene.items()
                    if isinstance(i, QGraphicsPixmapItem) and i.zValue() == 0), None)
        if base:
            center_scene = base.mapToScene(base.boundingRect().center())
            ti.setPos(center_scene - ti.boundingRect().center())

    def _on_text_color(self):
        c = QColorDialog.getColor()
        if c.isValid():
            self._apply_color_to_selection(c)

    def _on_font_changed(self, _):
        self._apply_font_to_selection()

    def _on_font_size(self, _):
        self._apply_font_to_selection()

    def _on_font_bold(self, _):
        self._apply_font_to_selection()

    def _on_font_italic(self, _):
        self._apply_font_to_selection()


    # -------- Scene / items ----------
    def _sync_handles(self):
        for it in self.scene.items():
            if isinstance(it, TransformHandle):
                it.update_position()

        # Keep callout connector lines live as inserts move/scale/rotate
        self._refresh_all_callouts()

    def _update_base_image(self):
        self.scene.clear()

        self.inserts = []
        self.bounding_boxes = []
        self.text_inserts = []
        self.tech_card_item = None
        self.tech_card_text = None

        self._callout_draw_mode = False
        self._callout_drag_start_scene = None
        self._callout_preview_rect_item = None
        self._callout_items_by_insert = {}

        self._create_insert_draw_mode = False
        self._create_insert_drag_start_scene = None
        self._create_insert_preview_rect_item = None
        self._create_insert_make_callout = False

        arr = np.asarray(self.doc.image, dtype=np.float32)
        if arr is None:
            return

        qimg = self._numpy_to_qimage(arr)
        bg = QGraphicsPixmapItem(QPixmap.fromImage(qimg))
        bg.setZValue(0)
        self.scene.addItem(bg)

        self._tech_init_catalog()
        if self.cb_tech.isChecked():
            self._tech_rebuild(live=True)

    def _load_from_file(self):
        fp, _ = QFileDialog.getOpenFileName(self, self.tr("Select Insert Image"), "", "Images (*.png *.jpg *.jpeg *.tif *.tiff)")
        if not fp: return
        pm = QPixmap(fp)
        if pm.isNull():
            QMessageBox.warning(self, self.tr("Load Failed"), self.tr("Could not load image."))
            return
        self._add_insert(pm)

    def _load_from_view(self):
        # list all open views via a helper the app already uses elsewhere (fallback to active only)
        candidates = []
        if hasattr(self.parent(), "_subwindow_docs"):
            for title, d in self.parent()._subwindow_docs():
                if d is self.doc:  # skip self
                    continue
                if getattr(d, "image", None) is not None:
                    candidates.append((title, d))
        if not candidates:
            main = self.parent()
            act_open = getattr(main, "act_open", None)
            actions = [Action("file", self.tr("Load Insert from File…"), "recommended",
                              self.tr("Picks an image file and adds it as an overlay."))]
            if act_open is not None and hasattr(main, "_subwindow_docs"):
                actions.append(Action("open", self.tr("Open an Image…"), "neutral",
                                      self.tr("Opens an image in SASpro (File > Open), then "
                                              "offers it here.")))
            choice = ask_action(self, self.tr("Insert"), self.tr(
                "No other image is open to use as an overlay."), actions, icon="info")
            if choice == "file":
                self._load_from_file()
            elif choice == "open":
                act_open.trigger()
                if any(d is not self.doc and getattr(d, "image", None) is not None
                       for _t, d in main._subwindow_docs()):
                    self._load_from_view()
            return

        names = [t for (t, _) in candidates]
        choice, ok = QInputDialog.getItem(self, self.tr("Load Insert from View"), self.tr("Choose:"), names, 0, False)
        if not ok: return
        self._add_insert_from_doc(candidates[names.index(choice)][1])

    def _add_insert_from_doc(self, d):
        """Add an open image (a view's document) as an RGB overlay: what
        Load Insert from View does with the image picked, and what a view
        dropped on that button does."""
        if d is None or getattr(d, "image", None) is None:
            return
        pm = QPixmap.fromImage(self._numpy_to_qimage(np.asarray(d.image, dtype=np.float32)))
        self._add_insert(pm)

    def _apply_current_controls_to_new_item(self, item: QGraphicsItem):
        """
        Push the current (possibly restored-from-QSettings) slider values onto a
        freshly created item. Without this, new items stay at scale/opacity 1.0
        until the user nudges a slider and fires valueChanged.

        Scale is only applied to new pixmap inserts (text is sized by its font).
        """
        try:
            if isinstance(item, QGraphicsPixmapItem) and item in self.inserts:
                item.setScale(max(0.01, float(self.sl_scale.value()) / 100.0))
            item.setOpacity(max(0.0, min(1.0, float(self.sl_opacity.value()) / 100.0)))
        except Exception:
            pass

    def _add_insert(self, pm: QPixmap):
        it = QGraphicsPixmapItem(pm)
        it.setFlags(
            QGraphicsItem.GraphicsItemFlag.ItemIsMovable |
            QGraphicsItem.GraphicsItemFlag.ItemIsSelectable |
            QGraphicsItem.GraphicsItemFlag.ItemIsFocusable |
            QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges
        )
        it.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        # Grab anywhere in the insert's box. Qt's default (MaskShape) only
        # answers on opaque pixels, so a signature PNG grabbed only on its ink.
        it.setShapeMode(QGraphicsPixmapItem.ShapeMode.BoundingRectShape)
        it.setTransformOriginPoint(it.boundingRect().center())
        it.setZValue(1)
        it._is_insert_item = True
        self.scene.addItem(it)
        self.inserts.append(it)

        # Must come after inserts.append() — the helper tests membership.
        self._apply_current_controls_to_new_item(it)

        TransformHandle(it, self.scene)

        if self.bounding_boxes_enabled:
            rect = QGraphicsRectItem(it.boundingRect())
            rect.setParentItem(it)
            rect.setPen(self.bounding_box_pen)
            rect.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            rect.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresParentOpacity, True)
            rect.setZValue(it.zValue() + 0.1)
            self.scene.addItem(rect)
            self.bounding_boxes.append(rect)

        it.setSelected(True)


    def _send_selected(self, key: str):
        # Several selected overlays move as one group, keeping their layout
        # (each to the same spot stacked them on top of each other).
        self._send_items_to_position(self._selected_overlays(), key)

    def _align_selected(self, key: str):
        """Line the selected overlays up with each other by the boxes drawn
        around them (after scale and rotation): left / hcenter / right edges or
        top / vcenter / bottom, to the outermost edge or the group's centre."""
        items = self._selected_overlays()
        if len(items) < 2:
            return
        boxes = [it.sceneBoundingRect() for it in items]
        group = QRectF()
        for b in boxes:
            group = group.united(b)
        for it, b in zip(items, boxes):
            if key == "left":
                d = QPointF(group.left() - b.left(), 0.0)
            elif key == "hcenter":
                d = QPointF(group.center().x() - b.center().x(), 0.0)
            elif key == "right":
                d = QPointF(group.right() - b.right(), 0.0)
            elif key == "top":
                d = QPointF(0.0, group.top() - b.top())
            elif key == "vcenter":
                d = QPointF(0.0, group.center().y() - b.center().y())
            elif key == "bottom":
                d = QPointF(0.0, group.bottom() - b.bottom())
            else:
                return
            it.setPos(it.pos() + d)
        self._sync_handles()

    def _update_align_buttons(self):
        try:
            n = len(self._selected_overlays())
            for b in getattr(self, "_align_buttons", ()):
                b.setEnabled(n >= 2)
        except RuntimeError:        # close() is clearing the scene
            pass


    # -------- Commands ----------
    def _selected_overlays(self) -> list:
        """Selected image inserts, text items and the Technical Card, each once
        (images first). The card's own text item counts as the card (the card
        holds the transform). Read from the scene's live selection: this runs
        on selectionChanged while close() clears the scene, when stored item
        references may already be deleted."""
        try:
            sel = self.scene.selectedItems()
        except RuntimeError:
            return []
        pix, texts, cards = [], [], []
        card = self.tech_card_item
        for it in sel:
            if isinstance(it, TechCardItem):
                cards.append(it)
            elif isinstance(it, QGraphicsTextItem):
                if card is not None and it is self.tech_card_text:
                    cards.append(card)
                else:
                    texts.append(it)
            elif isinstance(it, QGraphicsPixmapItem) and any(it is p for p in self.inserts):
                pix.append(it)
        out = []
        for it in pix + texts + cards:
            if not any(it is o for o in out):
                out.append(it)
        return out

    def _rotate_selected(self):
        for it in self._selected_overlays():
            it.setRotation(it.rotation() + 90)
        self._sync_handles()

    def _scale_selected(self, val):
        s = val / 100.0
        for it in self._selected_overlays():
            it.setScale(s)
            if it in self.inserts:
                # keep the child rect matching the pixmap's local bounds
                for box in self.bounding_boxes:
                    if box.parentItem() == it:
                        box.setRect(it.boundingRect())
        self._sync_handles()

    def _opacity_selected(self, val):
        o = val / 100.0
        for it in self._selected_overlays():
            it.setOpacity(o)

    def _toggle_boxes(self, state):
        self.bounding_boxes_enabled = bool(state)
        for r in self.bounding_boxes:
            r.setVisible(self.bounding_boxes_enabled)

    def _pick_box_color(self):
        c = QColorDialog.getColor(self.bounding_box_pen.color(), self, self.tr("Bounding Box Color"))
        if c.isValid():
            self.bounding_box_pen.setColor(c)
            self._refresh_all_boxes()
            self._save_persistent_ui()


    def _update_box_pen(self):
        style_map = {
            "Solid": Qt.PenStyle.SolidLine,
            "Dash": Qt.PenStyle.DashLine,
            "Dot": Qt.PenStyle.DotLine,
            "DashDot": Qt.PenStyle.DashDotLine,
            "DashDotDot": Qt.PenStyle.DashDotDotLine
        }
        self.bounding_box_pen.setWidth(self.sl_thick.value())
        self.bounding_box_pen.setStyle(style_map[self.cmb_style.currentText()])
        self.bounding_box_pen.setCosmetic(True)
        self._refresh_all_boxes()

    def _refresh_all_boxes(self):
        for r in self.bounding_boxes:
            r.setPen(self.bounding_box_pen)

    # snap an insert to one of 9 standard positions inside the base image
    def send_insert_to_position(self, item: QGraphicsItem, key: str):
        """Snap one insert (pixmap, text or the Technical Card) to one of 9 standard positions."""
        self._send_items_to_position([item], key)

    _POSITION_KEYS = ("top_left", "top_center", "top_right",
                      "middle_left", "center", "middle_right",
                      "bottom_left", "bottom_center", "bottom_right")

    def _send_items_to_position(self, items, key: str):
        """Move these overlays as one group so the box drawn around them (after
        scale and rotation) sits at a standard position, Margin X / Y in from the
        image edges. The unscaled size used before put a scaled insert off the
        margin, and two inserts with different scales did not line up."""
        if key not in self._POSITION_KEYS or not items:
            return
        base = next((i for i in self.scene.items()
                    if isinstance(i, QGraphicsPixmapItem) and i.zValue() == 0), None)
        if not base:
            return

        mx = self.sp_margin_x.value()
        my = self.sp_margin_y.value()
        br = base.sceneBoundingRect()
        box = QRectF()
        for it in items:
            box = box.united(it.sceneBoundingRect())

        if key.endswith("left"):
            x = br.left() + mx
        elif key.endswith("right"):
            x = br.right() - mx - box.width()
        else:
            x = br.center().x() - box.width() / 2
        if key.startswith("top"):
            y = br.top() + my
        elif key.startswith("bottom"):
            y = br.bottom() - my - box.height()
        else:
            y = br.center().y() - box.height() / 2

        d = QPointF(x - box.left(), y - box.top())
        for it in items:
            it.setPos(it.pos() + d)
        self._sync_handles()

    def _scrub_text_highlights_for_render(self):
        """
        Collapse any QTextCursor selections inside QGraphicsTextItem so no
        character-range highlight can be painted by Qt during scene.render().
        Also disable editing and selection temporarily to be extra safe.
        """
        self._text_restore = []  # stash state to restore after render

        for it in self.scene.items():
            if isinstance(it, QGraphicsTextItem):
                # Save the minimal state we need to restore
                self._text_restore.append((
                    it,
                    it.textInteractionFlags(),
                    it.flags(),
                    it.hasFocus()
                ))

                # 1) Collapse any in-text selection (this is the blue 'N' you see)
                cur = it.textCursor()
                # Force a definite collapse (some cases cur.hasSelection() is False
                # but an anchor remains; resetting both positions removes it):
                pos = cur.position()
                cur.setPosition(pos, QTextCursor.MoveMode.MoveAnchor)
                cur.setPosition(pos, QTextCursor.MoveMode.KeepAnchor)  # set, then collapse
                cur.clearSelection()
                it.setTextCursor(cur)

                # 2) Fully exit editing state
                it.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
                it.clearFocus()

                # 3) Make sure the item itself cannot be “selected” while we paint
                it.setSelected(False)
                it.setFlags(it.flags() & ~QGraphicsItem.GraphicsItemFlag.ItemIsSelectable)

                # 4) Ensure a repaint with the new state
                it.update()

    def _restore_text_state_after_render(self):
        if not hasattr(self, "_text_restore"):
            return
        for it, flags, item_flags, had_focus in self._text_restore:
            it.setTextInteractionFlags(flags)
            it.setFlags(item_flags)
            if had_focus:
                it.setFocus()
        self._text_restore = []


    # bake overlays into the doc
    def _affix_inserts(self):
        try:
            self._save_window_geometry()
        except Exception:
            pass

        has_any_overlay = bool(self.inserts) or bool(self.text_inserts) or (self.tech_card_item is not None)
        if not has_any_overlay:
            self._collapsible_sections["load"].setExpanded(True)
            point_at(self.grp_load, self.tr(
                "Nothing to affix yet. Add an overlay first: load an image here, add text (Text "
                "section) or turn on the Technical Card."))
            return

        for it in self.scene.selectedItems():
            it.setSelected(False)

        hidden_boxes = []
        if not self.bounding_boxes_enabled:
            for r in self.bounding_boxes:
                r.setVisible(False)
                hidden_boxes.append(r)

        items = []
        for it in self.scene.items():
            if isinstance(it, QGraphicsPixmapItem) and it.zValue() == 0:
                items.append(it)
            elif isinstance(it, QGraphicsPixmapItem) and it in self.inserts:
                items.append(it)
            elif isinstance(it, QGraphicsTextItem):
                items.append(it)
            elif isinstance(it, TechCardItem):
                items.append(it)
            elif getattr(it, "_is_callout_item", False) and it.isVisible():
                items.append(it)
            elif self.bounding_boxes_enabled and isinstance(it, QGraphicsRectItem) and it in self.bounding_boxes:
                items.append(it)

        bbox = QRectF()
        for it in items:
            bbox = bbox.united(it.sceneBoundingRect())
        bbox = bbox.normalized()

        x, y = int(bbox.left()), int(bbox.top())
        w, h = int(bbox.right()) - x, int(bbox.bottom()) - y
        if w <= 0 or h <= 0:
            return

        text_states = []
        for it in self.scene.items():
            if isinstance(it, QGraphicsTextItem):
                text_states.append((
                    it,
                    it.textInteractionFlags(),
                    it.textCursor(),
                    it.hasFocus()
                ))
                cur = it.textCursor()
                if cur.hasSelection():
                    cur.clearSelection()
                    it.setTextCursor(cur)
                it.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
                it.clearFocus()

        hidden = []
        for it in self.scene.items():
            if it not in items:
                it.setVisible(False)
                hidden.append(it)

        self._scrub_text_highlights_for_render()

        out = QImage(w, h, QImage.Format.Format_ARGB32)
        out.fill(Qt.GlobalColor.transparent)
        p = QPainter(out)
        self.scene.render(p, target=QRectF(0, 0, w, h), source=QRectF(x, y, w, h))
        p.end()

        self._restore_text_state_after_render()

        for it in hidden:
            it.setVisible(True)
        for r in hidden_boxes:
            r.setVisible(True)

        for it, flags, cursor, had_focus in text_states:
            it.setTextInteractionFlags(flags)
            it.setTextCursor(cursor)
            if had_focus:
                it.setFocus()

        arr = self._qimage_to_numpy(out)
        if arr.shape[2] == 4:
            arr = arr[:, :, :3]
        arr = np.clip(arr, 0.0, 1.0).astype(np.float32, copy=False)

        if hasattr(self.doc, "set_image"):
            self.doc.set_image(arr, step_name="Signature / Insert")
        else:
            self.doc.image = arr

        self._clear_inserts()
        self._update_base_image()

    def _clear_inserts(self):
        for it in list(self.inserts):
            self._remove_item_and_accessories(it)
        self.inserts.clear()

        for ti in list(self.text_inserts):
            self._remove_item_and_accessories(ti)
        self.text_inserts.clear()

        for r in list(self.bounding_boxes):
            try:
                self.scene.removeItem(r)
            except Exception:
                pass
        self.bounding_boxes.clear()

        for insert_item in list(self._callout_items_by_insert.keys()):
            self._clear_callout_for_item(insert_item)
        self._callout_items_by_insert.clear()

        if self._callout_preview_rect_item is not None:
            try:
                self.scene.removeItem(self._callout_preview_rect_item)
            except Exception:
                pass
            self._callout_preview_rect_item = None

        if self._create_insert_preview_rect_item is not None:
            try:
                self.scene.removeItem(self._create_insert_preview_rect_item)
            except Exception:
                pass
            self._create_insert_preview_rect_item = None

        self._create_insert_draw_mode = False
        self._create_insert_drag_start_scene = None
        self._create_insert_make_callout = False

    def _build_tech_field_catalog(self) -> dict[str, str]:
        """
        Returns a merged catalog of:
        - header-derived fields (OBJECT/DATE-OBS/etc) from the in-memory doc header
        - convenience fields (File/Size/Bit Depth/Mono)
        """
        doc = self._tech_active_doc()
        if doc is None:
            return {}

        meta = getattr(doc, "metadata", None) or {}

        # --- header from DocManager (in-memory) ---
        hdr_obj = self._tech_pick_header_obj(doc)
        H = self._tech_header_to_dict(hdr_obj)

        # Case-insensitive getter for FITS keys
        # (FITS keys are usually uppercase, but play safe)
        def hget(key: str) -> str:
            if not key:
                return ""
            if key in H:
                return H.get(key, "") or ""
            up = key.upper()
            if up in H:
                return H.get(up, "") or ""
            # last resort: scan once (small headers, OK)
            for k, v in H.items():
                if str(k).upper() == up:
                    return v or ""
            return ""

        # --- computed fields ---
        # File: prefer actual file path from metadata
        file_path = meta.get("file_path") or ""
        # Size: prefer header if available (NAXIS1/2), fallback to image shape
        naxis1 = hget("NAXIS1")
        naxis2 = hget("NAXIS2")
        if naxis1 and naxis2:
            size_str = f"{naxis1}×{naxis2}"
        else:
            img = getattr(doc, "image", None)
            try:
                if img is not None and hasattr(img, "shape"):
                    if img.ndim == 2:
                        h, w = img.shape[:2]
                    else:
                        h, w = img.shape[:2]
                    size_str = f"{w}×{h}"
                else:
                    size_str = ""
            except Exception:
                size_str = ""

        bit_depth = meta.get("bit_depth") or ""
        # Mono: metadata uses is_mono in your loader; your save uses "mono" sometimes; handle both
        mono_val = meta.get("is_mono", meta.get("mono", None))
        if mono_val is None:
            img = getattr(doc, "image", None)
            mono_val = bool(img.ndim == 2) if hasattr(img, "ndim") else False
        mono_str = "Yes" if bool(mono_val) else "No"

        # --- build catalog ---
        catalog: dict[str, str] = {}

        # 1) Header keys: include all FITS keys as selectable fields
        # (This is why your dropdown will finally show everything in that big list.)
        for k, v in H.items():
            ks = str(k).strip()
            if not ks:
                continue
            catalog[ks] = str(v).strip()

        # 2) Friendly extras (these are the ones you have in defaults)
        catalog.setdefault("File", str(file_path))
        catalog["Size"] = size_str
        catalog["Bit Depth"] = str(bit_depth)
        catalog["Mono"] = mono_str

        return catalog

    # ------------------ numpy/QImage bridges ------------------
    def _numpy_to_qimage(self, a: np.ndarray) -> QImage:
        a = np.asarray(a, dtype=np.float32)
        a = np.clip(a, 0.0, 1.0)
        if a.ndim == 2:
            a = a[..., None].repeat(3, axis=2)
        if a.shape[2] == 3:
            fmt, ch = QImage.Format.Format_RGB888, 3
        elif a.shape[2] == 4:
            fmt, ch = QImage.Format.Format_RGBA8888, 4
        else:
            raise ValueError(f"Unsupported shape {a.shape}")
        u8 = (a * 255.0).astype(np.uint8)
        u8 = np.ascontiguousarray(u8)
        h, w = u8.shape[:2]
        return QImage(u8.data, w, h, w*ch, fmt).copy()

    def _qimage_to_numpy(self, img: QImage) -> np.ndarray:
        q = img.convertToFormat(QImage.Format.Format_RGBA8888)
        w, h = q.width(), q.height()
        ptr = q.bits(); ptr.setsize(h * q.bytesPerLine())
        buf = np.frombuffer(ptr, dtype=np.uint8).reshape((h, q.bytesPerLine()))
        arr = buf[:, :w*4].reshape((h, w, 4)).astype(np.float32)/255.0
        return arr

    def _cancel_create_insert_mode(self):
        self._create_insert_draw_mode = False
        self._create_insert_drag_start_scene = None
        self._create_insert_make_callout = False
        self.view.unsetCursor()

        if self._create_insert_preview_rect_item is not None:
            try:
                self.scene.removeItem(self._create_insert_preview_rect_item)
            except Exception:
                pass
            self._create_insert_preview_rect_item = None

        self.lbl_callout_status.setText(self.tr("Create insert from current cancelled."))

    def _cancel_callout_draw_mode(self):
        self._callout_draw_mode = False
        self._callout_drag_start_scene = None
        self.view.unsetCursor()

        if self._callout_preview_rect_item is not None:
            try:
                self.scene.removeItem(self._callout_preview_rect_item)
            except Exception:
                pass
            self._callout_preview_rect_item = None

        self.lbl_callout_status.setText(self.tr("Set source region cancelled."))

    def eventFilter(self, obj, event):
        try:
            if obj is self.view.viewport():

                # ----------------------------------------------------------
                # Create insert from current mode
                # ----------------------------------------------------------
                if self._create_insert_draw_mode:
                    if event.type() == QEvent.Type.MouseButtonPress:
                        if event.button() == Qt.MouseButton.LeftButton:
                            pos = self.view.mapToScene(event.pos())
                            self._create_insert_drag_start_scene = pos
                            self._start_create_insert_preview_rect(pos)
                            return True
                        elif event.button() == Qt.MouseButton.RightButton:
                            self._cancel_create_insert_mode()
                            return True

                    if event.type() == QEvent.Type.MouseMove and self._create_insert_drag_start_scene is not None:
                        pos = self.view.mapToScene(event.pos())
                        self._update_create_insert_preview_rect(self._create_insert_drag_start_scene, pos)
                        return True

                    if event.type() == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
                        if self._create_insert_drag_start_scene is not None:
                            pos = self.view.mapToScene(event.pos())
                            rect = QRectF(self._create_insert_drag_start_scene, pos).normalized()
                            self._finish_create_insert_from_current(rect)
                            return True

                # ----------------------------------------------------------
                # Callout source region mode
                # ----------------------------------------------------------
                if self._callout_draw_mode:
                    if event.type() == QEvent.Type.MouseButtonPress:
                        if event.button() == Qt.MouseButton.LeftButton:
                            pos = self.view.mapToScene(event.pos())
                            self._callout_drag_start_scene = pos
                            self._start_callout_preview_rect(pos)
                            return True
                        elif event.button() == Qt.MouseButton.RightButton:
                            self._cancel_callout_draw_mode()
                            return True

                    if event.type() == QEvent.Type.MouseMove and self._callout_drag_start_scene is not None:
                        pos = self.view.mapToScene(event.pos())
                        self._update_callout_preview_rect(self._callout_drag_start_scene, pos)
                        return True

                    if event.type() == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
                        if self._callout_drag_start_scene is not None:
                            pos = self.view.mapToScene(event.pos())
                            rect = QRectF(self._callout_drag_start_scene, pos).normalized()
                            self._finish_set_source_region(rect)
                            return True

        except Exception:
            pass

        return super().eventFilter(obj, event)

    def _restore_window_geometry(self):
        try:
            s = QSettings()
            g = s.value("signature_insert/window_geometry", None)
            if g is not None:
                self.restoreGeometry(g)
        except Exception:
            pass

    def _save_window_geometry(self):
        try:
            s = QSettings()
            s.setValue("signature_insert/window_geometry", self.saveGeometry())
        except Exception:
            pass

    def showEvent(self, ev):
        super().showEvent(ev)
        if not getattr(self, "_geom_restored", False):
            self._geom_restored = True
            QTimer.singleShot(0, self._restore_window_geometry)

    def closeEvent(self, e):
        try:
            self._save_window_geometry()
        except Exception:
            pass
        try:
            self._save_persistent_ui()
        except Exception:
            pass
        try:
            self._release_memory()
        except Exception:
            pass
        super().closeEvent(e)

    def _release_memory(self):
        """Drop scene pixmaps / insert items so RAM can be reclaimed on close."""
        if getattr(self, "_memory_released", False):
            return
        self._memory_released = True

        try:
            self.inserts.clear()
        except Exception:
            self.inserts = []
        self.doc = None
        try:
            self.scene.clear()
        except Exception:
            pass

        try:
            from setiastro.saspro.free_torch_memory import trim_process_memory
            trim_process_memory()
        except Exception:
            pass
