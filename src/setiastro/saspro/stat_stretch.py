#saspro/stat_stretch.py
from __future__ import annotations
import weakref
from PyQt6.QtCore import QCoreApplication, Qt, QSize, QEvent
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel, QDoubleSpinBox,
    QCheckBox, QPushButton, QScrollArea, QWidget, QMessageBox, QSlider, QToolBar, QToolButton, QComboBox, QProgressBar, QApplication
)
from PyQt6.QtGui import QImage, QPixmap, QMouseEvent, QCursor, QIcon, QDrag
import numpy as np
from PyQt6 import sip
from PyQt6.QtCore import QObject, QThread, pyqtSignal, pyqtSlot, Qt, QSize, QEvent, QTimer, QSettings, QByteArray, QMimeData, QPoint
from PyQt6.QtWidgets import QProgressDialog, QApplication
from .doc_manager import ImageDocument
from setiastro.saspro.widgets.hold_preview import HoldPreview, compare_hint
# use your existing stretch code
from setiastro.saspro.imageops.stretch import (
    stretch_mono_image,
    stretch_color_image,
    _compute_blackpoint_sigma,
    _compute_blackpoint_sigma_per_channel,
)
from setiastro.saspro.help_support import make_help_button
from setiastro.saspro.thread_keeper import start_owned_thread, thread_running
from setiastro.saspro.memory_utils import same_pixels

from setiastro.saspro.widgets.preview_zoom import PreviewZoomBar
from setiastro.saspro.luminancerecombine import LUMA_PROFILES
from setiastro.saspro.shortcuts import PresetDragHandle, _pack_cmd_payload
from setiastro.saspro.resources import statstretch_path
from setiastro.saspro.dnd_mime import MIME_VIEWSTATE, MIME_CMD, MIME_MASK, MIME_ACTION

# ──────────────────────────────────────────────────────────────────────────────
# Workers
# ──────────────────────────────────────────────────────────────────────────────

class _StretchWorker(QObject):
    finished = pyqtSignal(object, str)  # (out_array_or_None, error_message_or_empty)

    def __init__(self, dialog_ref):
        super().__init__()
        self._dlg = dialog_ref

    @pyqtSlot()
    def run(self):
        try:
            if self._dlg is None or sip.isdeleted(self._dlg):
                self.finished.emit(None, "Dialog was closed.")
                return
            out = self._dlg._run_stretch()
            self.finished.emit(out, "")
        except Exception as e:
            self.finished.emit(None, str(e))


def _source_float(src) -> np.ndarray | None:
    """The dialog's source: the same read as every headless Statistical Stretch
    (ops.apply_result.source_float), so the two cannot drift. Read-only: no copy
    is made of a float32 image already in range."""
    from setiastro.saspro.ops.apply_result import source_float
    return source_float(src)


# ── Match to reference: which open views can be one ─────────────────────────

def _base_doc(doc):
    """The full-frame document behind a view's proxy or a preview tab."""
    from setiastro.saspro.headless_utils import unwrap_docproxy
    return unwrap_docproxy(doc)


def open_reference_views(main, target=None) -> list:
    """[(view title, document)] of the open images `target` can be matched to: every other
    one, each document once, always the whole image (never another view's preview tab)."""
    from setiastro.saspro.subwindow import _strip_ui_decorations
    docs = getattr(main, "_subwindow_docs", None)
    try:
        views = docs() if callable(docs) else []
    except Exception:
        views = []
    own = _base_doc(target)
    out, seen = [], set()
    for title, d in views:
        d = _base_doc(d)
        img = getattr(d, "image", None)
        if img is None or d is own or id(d) in seen:
            continue
        if img.ndim == 2 or (img.ndim == 3 and img.shape[2] in (1, 3)):
            seen.add(id(d))
            out.append((_strip_ui_decorations(title) or str(title), d))
    return out


def reference_pixels(target, ref_doc):
    """The reference's image, or the same part of it when `target` is a preview tab of an
    image of the same size."""
    img = ref_doc.image
    roi = getattr(target, "_roi_info", None)
    if roi:
        parent = getattr(roi.get("parent_doc"), "image", None)
        if parent is not None and parent.shape[:2] == img.shape[:2]:
            x, y, w, h = (int(v) for v in roi["roi"])
            return img[y:y + h, x:x + w]
    return img


def _reference_for_preset(main, target, name: str):
    """
    The pixels of the open view a preset's match_reference names, or None when the name is an
    image file (the core reads it). Anything else stops with the reason: a preset that says
    "match" must never run as a plain stretch.
    """
    import os
    from setiastro.saspro.luminancerecombine import _source_titles_of
    from setiastro.saspro.ops.tool_registry import ToolFailed
    want = str(name or "").strip()
    if not want:
        raise ToolFailed(QCoreApplication.translate("StatisticalStretchDialog",
            "Statistical Stretch: these settings match a reference, but name no reference view. Nothing was stretched."))
    named = [d for title, d in open_reference_views(main)
             if want.lower() in {title.strip().lower()} | _source_titles_of(d)]
    others = [d for d in named if d is not _base_doc(target)]
    if len(others) == 1:
        return reference_pixels(target, others[0])
    if others:
        raise ToolFailed(QCoreApplication.translate("StatisticalStretchDialog",
            "Statistical Stretch: {0} open views are called '{1}', so the reference to match is not clear. "
            "Rename one of them. Nothing was stretched.").format(len(others), want))
    if named:
        raise ToolFailed(QCoreApplication.translate("StatisticalStretchDialog",
            "Statistical Stretch: '{0}' is the reference to match, so it cannot be stretched to match itself. "
            "Nothing was stretched.").format(want))
    if os.path.isfile(want):
        return None
    raise ToolFailed(QCoreApplication.translate("StatisticalStretchDialog",
        "Statistical Stretch: the reference view '{0}' is not open. Open it, or choose another reference. "
        "Nothing was stretched.").format(want))


class _ReferenceCombo(QComboBox):
    """The reference list: asks for a fresh list each time it opens, so a view renamed or
    opened meanwhile is there."""
    about_to_open = pyqtSignal()

    def showPopup(self):
        self.about_to_open.emit()
        super().showPopup()


# ── Process console ──────────────────────────────────────────────────────────
# The black point and median the stretch uses are computed inside
# imageops.stretch; an Apply passes info={} and gets back what its MTF kernels
# were called with (imageops.stretch._note_kernel): (kernel name, bp, 1 - bp,
# rescaled median) per call. No recomputation, nothing patched.


from setiastro.saspro.console_lines import _describe_stat_stretch   # noqa: F401  (Qt-free, shared with the tool core)


def _clip_stats_numbers(imgf, sig, no_black_clip, luma_only, linked, mask):
    """The numbers behind the clip-stats label: (bp, bp3, clipped, total, masked)."""
    bp = None
    bp3 = None
    if imgf.ndim == 2 or (imgf.ndim == 3 and imgf.shape[2] == 1):
        mono = imgf.squeeze().astype(np.float32, copy=False)
        if no_black_clip:
            bp = float(mono.min())
        else:
            bp, _ = _compute_blackpoint_sigma(mono, sig)
        clipped = (mono <= bp)
    else:
        rgb = imgf.astype(np.float32, copy=False)
        if luma_only or linked:
            L = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
            if no_black_clip:
                bp = float(L.min())
            else:
                bp, _ = _compute_blackpoint_sigma(L, sig)
            clipped = (L <= bp)
        else:
            if no_black_clip:
                bp3 = np.array(
                    [float(rgb[..., 0].min()), float(rgb[..., 1].min()), float(rgb[..., 2].min())],
                    dtype=np.float32
                )
            else:
                bp3 = _compute_blackpoint_sigma_per_channel(rgb, sig).astype(np.float32, copy=False)
            clipped = np.any(rgb <= bp3.reshape((1, 1, 3)), axis=2)

    masked = None
    if mask is not None:
        affected = (mask > 0.01)
        masked = (int(np.count_nonzero(clipped & affected)), int(np.count_nonzero(affected)))
    return bp, bp3, int(np.count_nonzero(clipped)), int(clipped.size), masked


class _ClipStatsJob(QThread):
    """Clip stats off the GUI thread: on a 22 MP frame the per-channel black
    points and the clipped-pixel mask froze the dialog ~1.5 s at open and on
    every black-point change."""
    done = pyqtSignal(object)   # (snapshot, numbers) or (snapshot, None) for no image

    def __init__(self, src, snap: dict, mask):
        super().__init__()      # no parent: thread_keeper owns it
        self.src = src
        self.snap = dict(snap)
        self.mask = mask

    def run(self):
        try:
            imgf = _source_float(self.src)
            if imgf is None or imgf.size == 0:
                self.done.emit((self.snap, None))
                return
            sn = self.snap
            self.snap["ndim"] = imgf.ndim
            self.snap["nch"] = imgf.shape[2] if imgf.ndim == 3 else 1
            nums = _clip_stats_numbers(imgf, sn["sig"], sn["no_black_clip"], sn["luma_only"],
                                       sn["linked"], self.mask)
            self.done.emit((self.snap, nums))
        except Exception as e:
            self.done.emit((self.snap, e))


# ──────────────────────────────────────────────────────────────────────────────
# Dialog
# ──────────────────────────────────────────────────────────────────────────────

class StatisticalStretchDialog(QDialog):
    """
    Non-destructive preview; Apply commits to the document image.

    Auto-refresh pipeline (when enabled):
      • Any control change → _fast_timer (150 ms) → downsampled preview
      • Any control change → _full_timer  (800 ms) → full-res preview
    """

    # Maximum longest-side dimension used for the fast-preview downsample
    _FAST_PREVIEW_MAX_DIM = 512

    # The match last applied in this session, as (mode, weak reference to the document):
    # the next filter's dialog opens with it while that view is still open. Not a saved
    # setting: a new session starts with matching off.
    _last_match = None

    def __init__(self, parent, document: ImageDocument):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Statistical Stretch"))

        self.setWindowFlag(Qt.WindowType.Window, True)
        import platform
        if platform.system() == "Darwin":
            self.setWindowFlag(Qt.WindowType.Tool, True)
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setModal(False)
        try:
            self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        except Exception:
            pass

        # ── State ──────────────────────────────────────────────────────────
        self._main = parent
        self.doc = document

        self._last_preview = None
        self._preview_qimg = None
        self._before_preview = None
        self._preview_source = None
        self._preview_scale = 1.0
        self._fit_mode = True

        self._panning = False
        self._pan_last = None

        self._hdr_knee_user_locked = False
        self._pending_close = False
        self._suppress_replay_record = False
        self._headless = False   # True when constructed for a headless preset apply (no geometry save)

        self._clip_timer = None

        def _schedule_clip_stats():
            if getattr(self, "_job_running", False):
                return
            if sip.isdeleted(self):
                return
            t = getattr(self, "_clip_timer", None)
            if t is None:
                return
            t.start()

        self._schedule_clip_stats = _schedule_clip_stats

        self._thread = None
        self._worker = None
        self._follow_conn = None
        self._job_running = False
        self._job_mode = ""
        self._job_doc = None   # document a running job is pinned to (see _target_doc)

        # (fast preview removed — single debounced full-res pipeline only)

        # Match to reference
        self._match_pick = None        # weak reference to the chosen document
        self._match_docs = []          # weak references, one per row of the list
        self._match_missing = ""       # a name some settings asked for that is not open
        self._match_info = None        # the solved numbers of the last matched preview
        self._match_dm = None          # the DocManager whose signals are connected
        self._job_match = None         # the reference a running job is pinned to
        self._ran_params = None        # the settings the finished job ran with
        self._looks = []               # [(image, its statistics, linear / stretched)]

        if hasattr(self._main, "currentDocumentChanged"):
            try:
                self._main.currentDocumentChanged.connect(self._on_active_doc_changed)
                self._follow_conn = True
            except Exception:
                self._follow_conn = None

        # ──────────────────────────────────────────────────────────────────
        # Controls
        # ──────────────────────────────────────────────────────────────────

        # ── Target median: slider + spinbox side by side ──────────────────
        self.target_row = QWidget()
        tr_lay = QHBoxLayout(self.target_row)
        tr_lay.setContentsMargins(0, 0, 0, 0)
        tr_lay.setSpacing(6)

        self.sld_target = QSlider(Qt.Orientation.Horizontal)
        self.sld_target.setRange(1, 990)        # 0.001 .. 0.990
        self.sld_target.setValue(250)           # 0.25 default
        target_tip = self.tr(
            "Background brightness after the stretch, from 0 (black) to 1 (white). "
            "Higher = brighter image. Default 0.25; try 0.10–0.20 for a darker sky."
        )
        self.sld_target.setToolTip(target_tip)
        tr_lay.addWidget(self.sld_target, 1)

        self.spin_target = QDoubleSpinBox()
        self.spin_target.setRange(0.001, 0.99)
        self.spin_target.setSingleStep(0.001)
        self.spin_target.setValue(0.25)
        self.spin_target.setDecimals(3)
        self.spin_target.setFixedWidth(72)
        self.spin_target.setToolTip(target_tip)
        tr_lay.addWidget(self.spin_target)

        # ── Match to reference ────────────────────────────────────────────
        self.cmb_match = QComboBox()
        self.cmb_match.addItem(self.tr("Off"), "off")
        self.cmb_match.addItem(self.tr("Match background"), "background")
        self.cmb_match.addItem(self.tr("Match statistics"), "statistics")
        match_tip = self.tr(
            "Stretches this image to sit next to another open view that is already stretched, for "
            "example O III next to Ha.\n"
            "Match background: stretches with your settings, then moves the sky exactly onto the "
            "reference's sky. Highlights stay where your stretch put them.\n"
            "Match statistics: the whole stretch is worked out so that dark, middle and bright "
            "areas come out like the reference's. Your settings are not used."
        )
        self.cmb_match.setToolTip(match_tip)

        self.match_box = QWidget()
        mb_lay = QVBoxLayout(self.match_box)
        mb_lay.setContentsMargins(0, 0, 0, 0)
        mb_lay.setSpacing(4)
        ref_lay = QHBoxLayout()
        ref_lay.setSpacing(6)
        ref_tip = self.tr("The view to match. It should be stretched already; this tool never changes it.")
        lbl_ref = QLabel(self.tr("Reference:"))
        lbl_ref.setToolTip(ref_tip)
        ref_lay.addWidget(lbl_ref)
        self.cmb_match_ref = _ReferenceCombo()
        self.cmb_match_ref.setToolTip(ref_tip)
        self.cmb_match_ref.setPlaceholderText(self.tr("Choose a view"))
        self.cmb_match_ref.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cmb_match_ref.setMinimumContentsLength(14)
        ref_lay.addWidget(self.cmb_match_ref, 1)
        mb_lay.addLayout(ref_lay)
        self.lbl_match_hint = QLabel("")
        self.lbl_match_hint.setWordWrap(True)
        self.lbl_match_hint.setStyleSheet("color:#888;")
        mb_lay.addWidget(self.lbl_match_hint)
        self.lbl_match = QLabel("")
        self.lbl_match.setWordWrap(True)
        self.lbl_match.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.lbl_match.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        # room for three lines, so the controls below hardly move when the text changes
        self.lbl_match.setMinimumHeight(self.lbl_match.fontMetrics().lineSpacing() * 3 + 2)
        mb_lay.addWidget(self.lbl_match)
        self.match_box.setVisible(False)

        # ── Auto-refresh toggle ───────────────────────────────────────────
        self.chk_auto_refresh = QCheckBox(self.tr("Auto-refresh preview"))
        self.chk_auto_refresh.setChecked(True)
        self.chk_auto_refresh.setToolTip(self.tr(
            "Redraws the preview on its own shortly after you change any control. "
            "Turn off for very large images and click Preview when ready."
        ))

        # ── Linked channels ───────────────────────────────────────────────
        self.chk_linked = QCheckBox(self.tr("Linked channels"))
        self.chk_linked.setChecked(False)
        self.chk_linked.setToolTip(self.tr(
            "On: one black point and median for R, G and B, so color balance is kept. "
            "Off: each channel is stretched on its own, which removes a color cast but can shift balance."
        ))

        # ── Normalize ─────────────────────────────────────────────────────
        self.chk_normalize = QCheckBox(self.tr("Normalize to [0..1]"))
        self.chk_normalize.setChecked(False)
        self.chk_normalize.setToolTip(self.tr(
            "After the stretch, rescales the image so its brightest pixel is exactly 1.0 (full white)."
        ))

        # ── Black point sigma ─────────────────────────────────────────────
        self.row_bp = QWidget()
        bp_lay = QHBoxLayout(self.row_bp)
        bp_lay.setContentsMargins(0, 0, 0, 0)
        bp_lay.setSpacing(8)
        bp_lay.addWidget(QLabel(self.tr("Black point σ:")))

        self.sld_bp = QSlider(Qt.Orientation.Horizontal)
        self.sld_bp.setRange(50, 1000)
        self.sld_bp.setValue(500)
        bp_lay.addWidget(self.sld_bp, 1)

        self.lbl_bp = QLabel(f"{self.sld_bp.value()/100:.2f}")
        bp_lay.addWidget(self.lbl_bp)

        bp_tip = self.tr(
            "Black point (σ) controls how aggressively the dark background is clipped.\n"
            "Higher values clip more (darker background, more contrast), but can crush faint dust.\n"
            "Lower values preserve faint background, but may leave the image gray.\n"
            "Tip: start around 2.7–5.0 depending on gradient/noise."
        )
        self.row_bp.setToolTip(bp_tip)
        self.sld_bp.setToolTip(bp_tip)
        self.lbl_bp.setToolTip(bp_tip)

        # ── No black clipping ─────────────────────────────────────────────
        self.chk_no_black_clip = QCheckBox(self.tr("No black clipping (Old Stat Stretch behavior)"))
        self.chk_no_black_clip.setChecked(False)
        self.chk_no_black_clip.setToolTip(self.tr(
            "Disables black-point clipping.\n"
            "Uses the image minimum as the black point (preserves faint background),\n"
            "but the result may look flatter / hazier."
        ))

        # ── HDR compress ──────────────────────────────────────────────────
        self.chk_hdr = QCheckBox(self.tr("HDR highlight compress"))
        self.chk_hdr.setChecked(False)
        self.chk_hdr.setToolTip(self.tr(
            "Compresses bright highlights after the stretch.\n"
            "Use lightly: high values can flatten the image and create star ringing."
        ))

        self.hdr_row = QWidget()
        hdr_lay = QVBoxLayout(self.hdr_row)
        hdr_lay.setContentsMargins(0, 0, 0, 0)
        hdr_lay.setSpacing(6)

        row_a = QHBoxLayout()
        row_a.setContentsMargins(0, 0, 0, 0)
        row_a.setSpacing(8)
        lbl_hdr_amt_name = QLabel(self.tr("Amount:"))
        row_a.addWidget(lbl_hdr_amt_name)
        self.sld_hdr_amt = QSlider(Qt.Orientation.Horizontal)
        self.sld_hdr_amt.setRange(0, 100)
        self.sld_hdr_amt.setValue(15)
        row_a.addWidget(self.sld_hdr_amt, 1)
        self.lbl_hdr_amt = QLabel(f"{self.sld_hdr_amt.value()/100:.2f}")
        row_a.addWidget(self.lbl_hdr_amt)
        hdr_amt_tip = self.tr(
            "Compression strength (0–1).\n"
            "Start low (0.10–0.15). Too much can flatten the image and ring stars."
        )
        self.sld_hdr_amt.setToolTip(hdr_amt_tip)
        lbl_hdr_amt_name.setToolTip(hdr_amt_tip)

        row_k = QHBoxLayout()
        row_k.setContentsMargins(0, 0, 0, 0)
        row_k.setSpacing(8)
        lbl_hdr_knee_name = QLabel(self.tr("Knee:"))
        row_k.addWidget(lbl_hdr_knee_name)
        self.sld_hdr_knee = QSlider(Qt.Orientation.Horizontal)
        self.sld_hdr_knee.setRange(10, 95)
        self.sld_hdr_knee.setValue(75)
        row_k.addWidget(self.sld_hdr_knee, 1)
        self.lbl_hdr_knee = QLabel(f"{self.sld_hdr_knee.value()/100:.2f}")
        row_k.addWidget(self.lbl_hdr_knee)
        hdr_knee_tip = self.tr(
            "Brightness where compression begins (0–1); pixels below it are not touched. "
            "It follows the target median + 0.10 until you drag it. Typical: target median + 0.10 to + 0.20."
        )
        self.sld_hdr_knee.setToolTip(hdr_knee_tip)
        lbl_hdr_knee_name.setToolTip(hdr_knee_tip)

        hdr_lay.addLayout(row_a)
        hdr_lay.addLayout(row_k)
        self.hdr_row.setEnabled(False)

        # ── Luma-only ─────────────────────────────────────────────────────
        self.luma_row = QWidget()
        lr = QHBoxLayout(self.luma_row)
        lr.setContentsMargins(0, 0, 0, 0)
        lr.setSpacing(8)

        self.chk_luma_only = QCheckBox(self.tr("Luminance-only"))
        self.chk_luma_only.setChecked(False)
        self.chk_luma_only.setToolTip(self.tr(
            "Color images: stretches only the brightness and puts it back on the original colors, "
            "which keeps (and can boost) saturation. Linked channels is not used while this is on."
        ))

        self.cmb_luma = QComboBox()
        luma_mode_tip = self.tr(
            "How brightness is computed from R, G and B: a standard weighting (rec709 suits most "
            "broadband images) or your camera sensor's own response, if it is listed."
        )
        self.cmb_luma.setToolTip(luma_mode_tip)
        keys = list(LUMA_PROFILES.keys())

        def _cat(k):
            return str(LUMA_PROFILES.get(k, {}).get("category", ""))

        keys.sort(key=lambda k: (_cat(k), k.lower()))
        self.cmb_luma.addItems(keys)
        self.cmb_luma.setCurrentText("rec709")
        self.cmb_luma.setEnabled(False)

        lr.addWidget(self.chk_luma_only)
        lbl_luma_mode = QLabel(self.tr("Mode:"))
        lbl_luma_mode.setToolTip(luma_mode_tip)
        lr.addWidget(lbl_luma_mode)
        lr.addWidget(self.cmb_luma, 1)

        # ── Luma blend ────────────────────────────────────────────────────
        self.luma_blend_row = QWidget()
        lbr = QHBoxLayout(self.luma_blend_row)
        lbr.setContentsMargins(0, 0, 0, 0)
        lbr.setSpacing(8)
        lbr.addWidget(QLabel(self.tr("Luma blend:")))
        self.sld_luma_blend = QSlider(Qt.Orientation.Horizontal)
        self.sld_luma_blend.setRange(0, 100)
        self.sld_luma_blend.setValue(60)
        lbr.addWidget(self.sld_luma_blend, 1)
        self.lbl_luma_blend = QLabel(f"{self.sld_luma_blend.value()/100:.2f}")
        lbr.addWidget(self.lbl_luma_blend)

        tip = self.tr(
            "Blend between a normal linked RGB stretch (0.00) and a luminance-only stretch (1.00).\n"
            "Use this to tame the saturation punch of luma-only."
        )
        self.luma_blend_row.setToolTip(tip)
        self.sld_luma_blend.setToolTip(tip)
        self.lbl_luma_blend.setToolTip(tip)
        self.luma_blend_row.setEnabled(False)

        # ── Curves boost ──────────────────────────────────────────────────
        self.chk_curves = QCheckBox(self.tr("Curves boost"))
        self.chk_curves.setChecked(False)
        self.chk_curves.setToolTip(self.tr(
            "Adds a gentle S-curve after the stretch for extra contrast. "
            "Black, the target median and white stay where they are."
        ))

        self.curves_row = QWidget()
        self.curves_row.setToolTip(self.tr(
            "Strength of the S-curve (0–1). Higher = more contrast. Start around 0.20."
        ))
        cr_lay = QHBoxLayout(self.curves_row)
        cr_lay.setContentsMargins(0, 0, 0, 0)
        cr_lay.setSpacing(8)
        cr_lay.addWidget(QLabel(self.tr("Strength:")))
        self.sld_curves = QSlider(Qt.Orientation.Horizontal)
        self.sld_curves.setRange(0, 100)
        self.sld_curves.setValue(20)
        cr_lay.addWidget(self.sld_curves, 1)
        self.lbl_curves_val = QLabel(f"{self.sld_curves.value()/100:.2f}")
        cr_lay.addWidget(self.lbl_curves_val)
        self.curves_row.setEnabled(False)

        # ──────────────────────────────────────────────────────────────────
        # Preview UI
        # ──────────────────────────────────────────────────────────────────
        self.preview_label = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumSize(QSize(320, 240))
        self.preview_label.setScaledContents(False)
        self.preview_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

        self.preview_scroll = QScrollArea()
        self.preview_scroll.setWidgetResizable(False)
        self.preview_scroll.setWidget(self.preview_label)
        self.preview_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.preview_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.preview_scroll.viewport().installEventFilter(self)
        self._comparison = HoldPreview(
            self, self.preview_scroll, self._show_before, self._can_compare
        )
        self.preview_scroll.viewport().setToolTip(compare_hint(self.tr(
            "Preview of the stretch. Scroll the mouse wheel to zoom (hold Ctrl for bigger steps); "
            "drag with the left or middle button to pan."
        )))

        # ── Buttons ───────────────────────────────────────────────────────
        self.btn_preview = QPushButton(self.tr("Preview"))
        self.btn_apply   = QPushButton(self.tr("Apply"))
        self.btn_close   = QPushButton(self.tr("Close"))
        self.btn_reset   = QPushButton(self.tr("Reset ⟳"))

        self.btn_preview.setToolTip(self.tr(
            "Shows the stretch in the preview on the right. The image is not changed until you click Apply."
        ))
        self.btn_apply.setToolTip(self.tr(
            "Stretches the active image (only the masked area if it has an active mask) and closes this window. "
            "Undo brings it back."
        ))

        self.btn_clipstats = QPushButton(self.tr("Clip stats"))
        self.btn_clipstats.setToolTip(self.tr(
            "Counts the pixels at or below the black point, which turn pure black. "
            "It also updates on its own when you move Black point σ."
        ))
        self.lbl_clipstats = QLabel("")
        self.lbl_clipstats.setWordWrap(True)
        self.lbl_clipstats.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.lbl_clipstats.setMinimumHeight(38)
        self.lbl_clipstats.setFrameShape(QLabel.Shape.StyledPanel)
        self.lbl_clipstats.setFrameShadow(QLabel.Shadow.Sunken)
        self.lbl_clipstats.setContentsMargins(6, 4, 6, 4)

        # ── Busy indicator ────────────────────────────────────────────────
        self.busy_row = QWidget()
        br = QHBoxLayout(self.busy_row)
        br.setContentsMargins(0, 0, 0, 0)
        br.setSpacing(8)
        self.lbl_busy = QLabel(self.tr("Processing…"))
        self.lbl_busy.setStyleSheet("color:#888;")
        self.pbar_busy = QProgressBar()
        self.pbar_busy.setRange(0, 0)
        self.pbar_busy.setTextVisible(False)
        self.pbar_busy.setFixedHeight(10)
        br.addWidget(self.lbl_busy)
        br.addWidget(self.pbar_busy, 1)
        self.busy_row.setVisible(False)



        # ──────────────────────────────────────────────────────────────────
        # Layout
        # ──────────────────────────────────────────────────────────────────
        form = QFormLayout()
        form.addRow(self.tr("Match to reference:"), self.cmb_match)
        _lbl_match = form.labelForField(self.cmb_match)
        if _lbl_match is not None:
            _lbl_match.setToolTip(match_tip)
        form.addRow("", self.match_box)
        form.addRow(self.tr("Target median:"), self.target_row)
        _lbl_target = form.labelForField(self.target_row)
        if _lbl_target is not None:
            _lbl_target.setToolTip(target_tip)
        form.addRow("", self.chk_auto_refresh)
        form.addRow("", self.chk_linked)
        form.addRow("", self.row_bp)
        form.addRow("", self.chk_no_black_clip)
        form.addRow("", self.chk_hdr)
        form.addRow("", self.hdr_row)
        form.addRow("", self.luma_row)
        form.addRow("", self.luma_blend_row)
        form.addRow("", self.chk_normalize)
        form.addRow("", self.chk_curves)
        form.addRow("", self.curves_row)

        left = QVBoxLayout()
        left.addLayout(form)

        btn_row = QHBoxLayout()
        btn_row.addWidget(self.btn_preview)
        btn_row.addWidget(self.btn_apply)
        btn_row.addWidget(self.btn_clipstats)
        btn_row.addStretch(1)
        btn_row.addWidget(self.btn_reset)
        btn_row.addStretch(1)
        left.addLayout(btn_row)

        left.addWidget(self.lbl_clipstats)
        # ── Parameter slots: Store / Recall ────────────────────────────────
        self._param_slots: dict[int, dict] = {}

        slots_box = QVBoxLayout()
        slots_box.setSpacing(4)

        store_row = QHBoxLayout()
        store_row.addWidget(QLabel(self.tr("Store Parameters:")))
        self.btn_store_1 = QPushButton("1")
        self.btn_store_2 = QPushButton("2")
        self.btn_store_3 = QPushButton("3")
        for i, b in enumerate((self.btn_store_1, self.btn_store_2, self.btn_store_3), start=1):
            b.setFixedWidth(32)
            b.setToolTip(self.tr(
                "Saves all current settings in slot {0}; Recall {0} brings them back for quick A/B comparison."
            ).format(i))
            store_row.addWidget(b)
        store_row.addStretch(1)
        slots_box.addLayout(store_row)

        recall_row = QHBoxLayout()
        recall_row.addWidget(QLabel(self.tr("Recall Parameters:")))
        self.btn_recall_1 = QPushButton("1")
        self.btn_recall_2 = QPushButton("2")
        self.btn_recall_3 = QPushButton("3")
        for b in (self.btn_recall_1, self.btn_recall_2, self.btn_recall_3):
            b.setFixedWidth(32)
            b.setEnabled(False)  # disabled until something is stored in that slot
            recall_row.addWidget(b)
        recall_row.addStretch(1)
        slots_box.addLayout(recall_row)
        clear_row = QHBoxLayout()
        self.btn_clear_slots = QPushButton(self.tr("Clear All Stored Parameters"))
        clear_row.addWidget(self.btn_clear_slots)
        clear_row.addStretch(1)
        slots_box.addLayout(clear_row)
        left.addLayout(slots_box)        
        left.addWidget(self.busy_row)

        left.addStretch(1)

        # ── Drag-to-canvas grip (PI-style "new instance") ─────────────────
        drag_row = QHBoxLayout()
        drag_row.setContentsMargins(0, 0, 0, 0)
        self.preset_drag_handle = PresetDragHandle(
            "stat_stretch",
            self._stretch_params,
            icon=QIcon(statstretch_path),
            tooltip=self.tr(
                "Drag to the canvas to create a Statistical Stretch shortcut with these settings. "
                "Drop it on an image instead to apply them there without opening this window."
            ),
            parent=self,
        )
        drag_row.addWidget(self.preset_drag_handle)
        drag_row.addStretch(1)
        self.btn_help = make_help_button("stat_stretch", self)
        drag_row.addWidget(self.btn_help)
        left.addLayout(drag_row)

        right = QVBoxLayout()
        right.addWidget(self.preview_scroll, 1)
        self.zoom_bar = PreviewZoomBar(
            self, self.preview_scroll.viewport(),
            zoom_in=lambda: self._zoom_by(1.25),
            zoom_out=lambda: self._zoom_by(0.8),
            actual=self._zoom_reset_100, fit=self._fit_preview,
            scale=self._source_zoom, reduced=self._reduced_preview,
            native_middle=True,
        )
        right.addWidget(self.zoom_bar)

        main_lay = QHBoxLayout(self)
        main_lay.addLayout(left, 0)
        main_lay.addLayout(right, 1)

        # ──────────────────────────────────────────────────────────────────
        # Wiring
        # ──────────────────────────────────────────────────────────────────

        # Target median: slider ↔ spinbox sync
        def _on_target_slider(v: int):
            val = v / 1000.0
            self.spin_target.blockSignals(True)
            self.spin_target.setValue(val)
            self.spin_target.blockSignals(False)
            self._on_any_control_changed()
            self._suggest_hdr_knee_from_target()

        def _on_target_spin(val: float):
            self.sld_target.blockSignals(True)
            self.sld_target.setValue(int(round(val * 1000)))
            self.sld_target.blockSignals(False)
            self._on_any_control_changed()
            self._suggest_hdr_knee_from_target()

        self.sld_target.valueChanged.connect(_on_target_slider)
        self.spin_target.valueChanged.connect(_on_target_spin)

        # Black point slider
        def _on_bp_changed(v: int):
            self.lbl_bp.setText(f"{v/100:.2f}")
            self._schedule_clip_stats()
            self._on_any_control_changed()

        self.sld_bp.valueChanged.connect(_on_bp_changed)

        # No-black-clip
        def _on_no_black_clip_toggled(on: bool):
            self.row_bp.setEnabled(not on)
            self._schedule_clip_stats()
            self._on_any_control_changed()

        self.chk_no_black_clip.toggled.connect(_on_no_black_clip_toggled)
        _on_no_black_clip_toggled(self.chk_no_black_clip.isChecked())

        # Curves
        self.chk_curves.toggled.connect(self.curves_row.setEnabled)
        self.chk_curves.toggled.connect(lambda _: self._on_any_control_changed())
        self.sld_curves.valueChanged.connect(lambda v: (
            self.lbl_curves_val.setText(f"{v/100:.2f}"),
            self._on_any_control_changed(),
        ))

        # HDR
        self.chk_hdr.toggled.connect(self.hdr_row.setEnabled)
        self.chk_hdr.toggled.connect(lambda _: self._on_any_control_changed())
        self.sld_hdr_amt.valueChanged.connect(lambda v: (
            self.lbl_hdr_amt.setText(f"{v/100:.2f}"),
            self._on_any_control_changed(),
        ))
        self.sld_hdr_knee.valueChanged.connect(lambda v: (
            self.lbl_hdr_knee.setText(f"{v/100:.2f}"),
            self._on_any_control_changed(),
        ))
        self.sld_hdr_knee.sliderPressed.connect(lambda: setattr(self, "_hdr_knee_user_locked", True))

        # Luma blend slider
        self.sld_luma_blend.valueChanged.connect(lambda v: (
            self.lbl_luma_blend.setText(f"{v/100:.2f}"),
            self._on_any_control_changed(),
        ))

        # Checkboxes that affect output
        self.chk_linked.toggled.connect(lambda _: self._on_any_control_changed())
        self.chk_normalize.toggled.connect(lambda _: self._on_any_control_changed())
        self.cmb_luma.currentTextChanged.connect(lambda _: self._on_any_control_changed())



        # Main buttons
        self.btn_preview.clicked.connect(self._do_preview)
        self.btn_apply.clicked.connect(self._do_apply)
        self.btn_reset.clicked.connect(self._reset_defaults)
        self.btn_close.clicked.connect(self.close)
        self.btn_clipstats.clicked.connect(self._do_clip_stats)

        # ── Auto-refresh timers ───────────────────────────────────────────

        # Full-res preview — fires 800 ms after last change
        self._full_timer = QTimer(self)
        self._full_timer.setSingleShot(True)
        self._full_timer.setInterval(800)
        self._full_timer.timeout.connect(self._do_preview)

        # Clip stats debounce timer
        self._clip_timer = QTimer(self)
        self._clip_timer.setSingleShot(True)
        self._clip_timer.setInterval(500)
        self._clip_timer.timeout.connect(self._do_clip_stats)

        # Rebuild _schedule_clip_stats now that timer exists
        def _schedule_clip_stats():
            if getattr(self, "_job_running", False):
                self._clip_pending = True     # run when the job finishes
                return
            if sip.isdeleted(self):
                return
            t = getattr(self, "_clip_timer", None)
            if t is None:
                return
            t.start()

        self._schedule_clip_stats = _schedule_clip_stats

        # Luma-only unified handler
        def _on_luma_only_toggled(on: bool):
            self.cmb_luma.setEnabled(on)
            self.chk_linked.setEnabled(not on)
            self.luma_blend_row.setEnabled(on)
            self._schedule_clip_stats()
            self._on_any_control_changed()

        self._load_settings()
        self.chk_luma_only.toggled.connect(_on_luma_only_toggled)
        _on_luma_only_toggled(self.chk_luma_only.isChecked())

        # Settings persistence
        self.spin_target.valueChanged.connect(self._save_settings)
        self.sld_target.valueChanged.connect(self._save_settings)
        self.chk_auto_refresh.toggled.connect(self._save_settings)
        self.chk_auto_refresh.toggled.connect(self._on_auto_refresh_toggled)
        self.chk_linked.toggled.connect(self._save_settings)
        self.chk_normalize.toggled.connect(self._save_settings)
        self.sld_bp.valueChanged.connect(self._save_settings)
        self.chk_no_black_clip.toggled.connect(self._save_settings)
        self.chk_hdr.toggled.connect(self._save_settings)
        self.sld_hdr_amt.valueChanged.connect(self._save_settings)
        self.sld_hdr_knee.valueChanged.connect(self._save_settings)
        self.chk_luma_only.toggled.connect(self._save_settings)
        self.cmb_luma.currentTextChanged.connect(self._save_settings)
        self.sld_luma_blend.valueChanged.connect(self._save_settings)
        self.chk_curves.toggled.connect(self._save_settings)
        self.sld_curves.valueChanged.connect(self._save_settings)

        self.btn_store_1.clicked.connect(lambda: self._store_param_slot(1))
        self.btn_store_2.clicked.connect(lambda: self._store_param_slot(2))
        self.btn_store_3.clicked.connect(lambda: self._store_param_slot(3))
        self.btn_recall_1.clicked.connect(lambda: self._recall_param_slot(1))
        self.btn_recall_2.clicked.connect(lambda: self._recall_param_slot(2))
        self.btn_recall_3.clicked.connect(lambda: self._recall_param_slot(3))
        self.btn_clear_slots.clicked.connect(self._clear_all_param_slots)
        self._load_param_slots()

        # Match to reference: the list follows the open views
        self.cmb_match.currentIndexChanged.connect(self._on_match_mode_changed)
        self.cmb_match_ref.currentIndexChanged.connect(self._on_match_ref_changed)
        self.cmb_match_ref.about_to_open.connect(self._refresh_match_refs)
        dm = getattr(self._main, "docman", None) or getattr(self._main, "doc_manager", None)
        if hasattr(dm, "documentAdded") and hasattr(dm, "documentRemoved"):
            try:
                dm.documentAdded.connect(self._on_open_docs_changed)
                dm.documentRemoved.connect(self._on_open_docs_changed)
                self._match_dm = dm
            except Exception:
                self._match_dm = None
        self.finished.connect(self._match_shutdown)     # Esc ends here without a closeEvent
        self._restore_last_match()

        self._suggest_hdr_knee_from_target()
        self._populate_initial_preview()
        # If auto-refresh was saved as enabled, kick off an immediate preview
        if self.chk_auto_refresh.isChecked():
            self._full_timer.start()

    # ──────────────────────────────────────────────────────────────────────────
    # Auto-refresh
    # ──────────────────────────────────────────────────────────────────────────
    def _on_auto_refresh_toggled(self, on: bool):
        """When auto-refresh is enabled, immediately kick off a preview."""
        if on:
            self._full_timer.start()

    # ──────────────────────────────────────────────────────────────────────────
    # Match to reference
    # ──────────────────────────────────────────────────────────────────────────
    def _match_mode(self) -> str:
        return str(self.cmb_match.currentData() or "off")

    def _match_ref_doc(self):
        """The chosen reference while it is an open view other than the target, else None."""
        i = self.cmb_match_ref.currentIndex()
        return self._match_docs[i]() if 0 <= i < len(self._match_docs) else None

    def _match_request(self):
        """What a job needs to know about the match: None when matching is off, or when there
        is no reference to match (`_match_mode()` tells the two apart). GUI thread."""
        mode = self._match_mode()
        doc = self._match_ref_doc() if mode != "off" else None
        if doc is None or getattr(doc, "image", None) is None:
            return None
        return dict(mode=mode, name=self.cmb_match_ref.currentText(), doc=weakref.ref(doc),
                    image=reference_pixels(self.doc, doc))

    def _on_match_mode_changed(self, *_):
        self._match_info = None
        if self._match_mode() != "off":
            self._refresh_match_refs()
            if self._match_pick is None and not self._match_missing:
                self._pick_default_reference()
        self._sync_match_controls()
        self._schedule_clip_stats()
        self._on_any_control_changed()

    def _on_match_ref_changed(self, *_):
        doc = self._match_ref_doc()
        if doc is not None:
            self._match_pick = weakref.ref(doc)
            self._match_missing = ""
        self._match_info = None
        self._sync_match_controls()
        self._on_any_control_changed()

    def _pick_default_reference(self):
        """The first other view that is stretched, or the only one there is."""
        from setiastro.saspro.first_steps_tour import stretch_state
        docs = [r() for r in self._match_docs]
        for i, d in enumerate(docs):
            if d is not None and stretch_state(d.image) == "stretched":
                self.cmb_match_ref.setCurrentIndex(i)
                return
        if len(docs) == 1:
            self.cmb_match_ref.setCurrentIndex(0)

    def _refresh_match_refs(self):
        """Fill the reference list from the open views, keeping the choice. A choice that is
        the active view itself is only set aside (click the image to stretch and it is back);
        one that was closed is forgotten."""
        if sip.isdeleted(self):
            return
        views = open_reference_views(self._main, self.doc)
        pick = self._match_pick() if self._match_pick is not None else None
        rows = [d for _t, d in views]
        if pick is not None and not any(d is pick for d in rows) and pick is not _base_doc(self.doc):
            pick = None
        if pick is None:
            self._match_pick = None
        combo = self.cmb_match_ref
        before = self._match_ref_doc()
        combo.blockSignals(True)
        try:
            combo.clear()
            combo.addItems([t for t, _d in views])
            self._match_docs = [weakref.ref(d) for d in rows]
            combo.setCurrentIndex(next((i for i, d in enumerate(rows) if d is pick), -1))
        finally:
            combo.blockSignals(False)
        if self._match_ref_doc() is not before:
            self._match_info = None
        self._sync_match_controls()

    def _on_open_docs_changed(self, _doc=None):
        # The main window opens / closes the view in its own slot of the same signal
        self._looks = []
        QTimer.singleShot(0, self._refresh_after_docs_changed)

    def _refresh_after_docs_changed(self):
        if sip.isdeleted(self) or self._match_dm is None or self._match_mode() == "off":
            return
        had = self._match_ref_doc()
        self._refresh_match_refs()
        if self._match_ref_doc() is not had:
            self._on_any_control_changed()

    def _set_match(self, mode, name: str = ""):
        """Set mode and reference from settings that name the view (a preset, a slot)."""
        from setiastro.saspro.luminancerecombine import _source_titles_of
        from setiastro.saspro.imageops.stretch_match import normalize_mode
        try:
            mode = normalize_mode(mode)
        except Exception:
            mode = "off"
        self.cmb_match.blockSignals(True)
        self.cmb_match.setCurrentIndex(max(0, self.cmb_match.findData(mode)))
        self.cmb_match.blockSignals(False)
        self._match_info, self._match_missing = None, ""
        if mode != "off":
            want = str(name or "").strip().lower()
            hits = [d for t, d in open_reference_views(self._main)
                    if want and want in {t.strip().lower()} | _source_titles_of(d)]
            self._match_pick = weakref.ref(hits[0]) if len(hits) == 1 else None
            if self._match_pick is None:
                self._match_missing = str(name or "").strip()
            self._refresh_match_refs()
        self._sync_match_controls()

    def _restore_last_match(self):
        """Carry the match on from the image stretched before this one (S, then O, both to
        Ha), if its reference is still open."""
        last = StatisticalStretchDialog._last_match
        doc = last[1]() if last else None
        if doc is not None and any(d is doc for _t, d in open_reference_views(self._main, self.doc)):
            self._match_pick = last[1]
            self.cmb_match.blockSignals(True)
            self.cmb_match.setCurrentIndex(self.cmb_match.findData(last[0]))
            self.cmb_match.blockSignals(False)
            self._refresh_match_refs()
        self._sync_match_controls()

    def _sync_match_controls(self):
        """Grey out what the chosen match does not use, and say what it does use."""
        mode = self._match_mode()
        free = mode != "statistics"      # Match statistics works everything out itself ...
        luma_on = self.chk_luma_only.isChecked()
        img = getattr(self.doc, "image", None)
        colour = img is not None and img.ndim == 3 and img.shape[2] >= 3
        self.match_box.setVisible(mode != "off")
        self.target_row.setEnabled(free)
        self.chk_no_black_clip.setEnabled(free)
        self.row_bp.setEnabled(free and not self.chk_no_black_clip.isChecked())
        self.chk_hdr.setEnabled(free)
        self.hdr_row.setEnabled(free and self.chk_hdr.isChecked())
        self.chk_curves.setEnabled(free)
        self.curves_row.setEnabled(free and self.chk_curves.isChecked())
        self.chk_normalize.setEnabled(free)
        self.luma_row.setEnabled(free)
        self.luma_blend_row.setEnabled(free and luma_on)
        # ... but for a colour image Linked says whose colours to keep
        self.chk_linked.setEnabled(not luma_on if free else colour)
        if not getattr(self, "_job_running", False):
            ready = mode == "off" or self._match_ref_doc() is not None
            self.btn_preview.setEnabled(ready)
            self.btn_apply.setEnabled(ready)
        if mode == "background":
            self.lbl_match_hint.setText(self.tr(
                "All settings apply. After the stretch, the sky is moved to the reference's level."))
        elif mode == "statistics":
            self.lbl_match_hint.setText(self.tr(
                "Everything comes from the reference. Linked channels keeps this image's own colors; "
                "off matches each channel on its own.") if colour else self.tr(
                "Everything comes from the reference, so the settings below are not used."))
        self._update_match_status()

    def _update_match_status(self):
        """The line under the reference: what is missing, or what the last preview reached."""
        text, warn = "", False
        m = self._match_info
        if self._match_mode() == "off":
            pass
        elif self._match_ref_doc() is None:
            warn = True
            pick = self._match_pick() if self._match_pick is not None else None
            if self._match_missing:
                text = self.tr("The view '{0}' is not open. Open it, or choose another one.").format(self._match_missing)
            elif pick is not None:
                text = self.tr("The active view is the reference itself. Click the image you want to stretch.")
            elif not self._match_docs:
                text = self.tr("No other view is open. Open the image to match, already stretched, "
                               "then choose it here.")
            else:
                text = self.tr("Choose the view to match.")
        elif m is not None and m.get("state") == "linear":
            warn = True
            text = self.tr("'{0}' looks linear (not stretched yet), so the result comes out almost black. "
                           "Stretch the reference first.").format(m["reference"])
        elif m is not None:
            num = lambda v: " / ".join(f"{x:.3f}" for x in v)   # noqa: E731
            if m["mode"] == "background":
                text = self.tr("Sky: {0} after your stretch, moved to {1}. Reference: {2}.").format(
                    num(m["stretched_sky"]), num(m["result_sky"]), num(m["reference_sky"]))
            else:
                text = self.tr("Sky: {0}, reference: {1}. Median: {2:.3f}.").format(
                    num(m["result_sky"]), num(m["reference_sky"]), m["result_median"])
            if m["mode"] == "statistics" and max(
                    a - b for a, b in zip(m["result_sky"], m["reference_sky"])) > 0.01:
                text += " " + self.tr("The sky stays brighter than the reference's: any darker and its noise "
                                      "would turn black. Match background puts it on the reference exactly.")
            elif m["mode"] == "background" and any(
                    s > 0.08 + 2.0 * max(r, 0.0) for s, r in zip(m["stretched_sky"], m["reference_sky"])):
                text += " " + self.tr("The sky came down a long way, which makes its noise stand out; "
                                      "a lower Target median keeps it smoother.")
            elif not m["same_place"]:
                text += " " + self.tr("The sky was measured in a different place in each image.")
        self.lbl_match.setStyleSheet("color:#e0a030;" if warn else "")
        self.lbl_match.setText(text)

    def _look(self, image, imgf=None):
        """(statistics, "linear" / "stretched" / "unsure") of an image, kept between previews."""
        for img, look, state in self._looks:
            if same_pixels(img, image):
                return look, state
        from setiastro.saspro.first_steps_tour import stretch_state
        from setiastro.saspro.imageops.stretch_match import Look
        look = Look(imgf if imgf is not None else _source_float(image))
        got = (look, stretch_state(look.samples))
        self._looks = self._looks[-1:] + [(image,) + got]
        return got

    def _reference_looks_linear(self) -> bool:
        m = self._match_request()
        return m is not None and self._look(m["image"])[1] == "linear"

    def _run_match(self, imgf: np.ndarray, p: dict, match: dict, info: dict) -> np.ndarray:
        """The stretch solved to the reference (the shared core). Worker thread."""
        from setiastro.saspro.tool_cores.stat_stretch import resolve_params
        from setiastro.saspro.imageops.stretch_match import match_stretch
        ref, state = self._look(match["image"])
        own, _ = self._look(self._target_doc().image, imgf)
        out = match_stretch(imgf, None, resolve_params(p), match["mode"], info=info,
                            target_look=own, reference_look=ref)
        info["match"].update(reference=match["name"], state=state)
        return out

    def _match_shutdown(self, *_):
        """Once, however the window goes: unhook from the DocManager, drop the statistics."""
        dm, self._match_dm = self._match_dm, None
        self._looks = []
        if dm is not None:
            for sig in (dm.documentAdded, dm.documentRemoved):
                try:
                    sig.disconnect(self._on_open_docs_changed)
                except Exception:
                    pass

    # ── Parameter slots ───────────────────────────────────────────────────────

    _GOLD_STYLE = "QPushButton { color: #d4af37; font-weight: bold; }"

    def _store_param_slot(self, slot: int):
        """Snapshot every adjustable control into the given slot (1-3)."""
        p = self._stretch_params()
        self._param_slots[slot] = p
        try:
            btn = getattr(self, f"btn_recall_{slot}")
            btn.setEnabled(True)
            btn.setStyleSheet(self._GOLD_STYLE)
            btn.setToolTip(self.tr("Recall: target={0:.3f}").format(p['target_median']))
        except Exception:
            pass
        try:
            store_btn = getattr(self, f"btn_store_{slot}")
            store_btn.setStyleSheet(self._GOLD_STYLE)
        except Exception:
            pass
        try:
            self._save_param_slots()
        except Exception:
            pass

    def _clear_all_param_slots(self):
        """Clear all stored parameter slots and reset button styling."""
        self._param_slots.clear()
        for slot in (1, 2, 3):
            try:
                recall_btn = getattr(self, f"btn_recall_{slot}")
                recall_btn.setEnabled(False)
                recall_btn.setStyleSheet("")
                recall_btn.setToolTip("")
            except Exception:
                pass
            try:
                store_btn = getattr(self, f"btn_store_{slot}")
                store_btn.setStyleSheet("")
            except Exception:
                pass
        try:
            self._save_param_slots()
        except Exception:
            pass

    def seed_from_preset(self, p: dict | None) -> None:
        """
        Public: load a preset dict (same schema as _stretch_params) into the
        live controls, mirroring _recall_param_slot's widget-push logic exactly
        — same blockSignals guards, the _hdr_knee_user_locked set (so a seeded
        hdr_knee isn't overwritten by _suggest_hdr_knee_from_target), and the
        dependent enable-state fixups.

        Called by open_stat_stretch_with_preset() after construction so a
        double-clicked shortcut opens the dialog seeded with its settings.
        Divisor traps are handled here (widget = preset_value * scale), the
        inverse of _stretch_params()'s value/scale on the way out.
        """
        if not p:
            return

        widgets = [
            self.sld_target, self.spin_target,
            self.chk_linked, self.chk_normalize,
            self.sld_bp, self.chk_no_black_clip,
            self.chk_hdr, self.sld_hdr_amt, self.sld_hdr_knee,
            self.chk_luma_only, self.cmb_luma, self.sld_luma_blend,
            self.chk_curves, self.sld_curves,
        ]
        for w in widgets:
            try:
                w.blockSignals(True)
            except Exception:
                pass

        try:
            self._hdr_knee_user_locked = True  # seeded knee should stick exactly

            target = float(p.get("target_median", 0.25))
            self.spin_target.setValue(target)
            self.sld_target.setValue(int(round(target * 1000)))

            self.chk_linked.setChecked(bool(p.get("linked", False)))
            self.chk_normalize.setChecked(bool(p.get("normalize", False)))

            bp_sigma = float(p.get("blackpoint_sigma", 5.0))
            self.sld_bp.setValue(int(round(bp_sigma * 100)))
            self.lbl_bp.setText(f"{bp_sigma:.2f}")
            self.chk_no_black_clip.setChecked(bool(p.get("no_black_clip", False)))

            self.chk_hdr.setChecked(bool(p.get("hdr_compress", False)))
            hdr_amt = float(p.get("hdr_amount", 0.15))
            self.sld_hdr_amt.setValue(int(round(hdr_amt * 100)))
            self.lbl_hdr_amt.setText(f"{hdr_amt:.2f}")
            # no knee in the preset: the dialog's own default, target + 0.10, which
            # then follows the target as in a freshly opened dialog
            if "hdr_knee" in p:
                hdr_knee = float(p["hdr_knee"])
            else:
                hdr_knee = float(np.clip(target + 0.10, 0.10, 0.95))
                self._hdr_knee_user_locked = False
            self.sld_hdr_knee.setValue(int(round(hdr_knee * 100)))
            self.lbl_hdr_knee.setText(f"{hdr_knee:.2f}")

            self.chk_luma_only.setChecked(bool(p.get("luma_only", False)))
            luma_mode = str(p.get("luma_mode", "rec709"))
            if self.cmb_luma.findText(luma_mode) >= 0:
                self.cmb_luma.setCurrentText(luma_mode)
            luma_blend = float(p.get("luma_blend", 0.6))
            self.sld_luma_blend.setValue(int(round(luma_blend * 100)))
            self.lbl_luma_blend.setText(f"{luma_blend:.2f}")

            self.chk_curves.setChecked(bool(p.get("apply_curves", False)))
            curves_boost = float(p.get("curves_boost", 0.2))
            self.sld_curves.setValue(int(round(curves_boost * 100)))
            self.lbl_curves_val.setText(f"{curves_boost:.2f}")
        finally:
            for w in widgets:
                try:
                    w.blockSignals(False)
                except Exception:
                    pass

        self._set_match(p.get("match_mode"), p.get("match_reference") or "")

        # Re-apply dependent enable/disable states (same as _recall_param_slot tail)
        try:
            self.row_bp.setEnabled(not self.chk_no_black_clip.isChecked())
        except Exception:
            pass
        try:
            self.hdr_row.setEnabled(self.chk_hdr.isChecked())
        except Exception:
            pass
        try:
            self.curves_row.setEnabled(self.chk_curves.isChecked())
        except Exception:
            pass
        try:
            luma_on = self.chk_luma_only.isChecked()
            self.cmb_luma.setEnabled(luma_on)
            self.luma_blend_row.setEnabled(luma_on)
            self.chk_linked.setEnabled(not luma_on)
        except Exception:
            pass
        self._sync_match_controls()

        self._schedule_clip_stats()

    def _recall_param_slot(self, slot: int):
        """Restore all controls from the given slot and trigger a preview."""
        p = self._param_slots.get(slot)
        if not p:
            return

        widgets = [
            self.sld_target, self.spin_target,
            self.chk_linked, self.chk_normalize,
            self.sld_bp, self.chk_no_black_clip,
            self.chk_hdr, self.sld_hdr_amt, self.sld_hdr_knee,
            self.chk_luma_only, self.cmb_luma, self.sld_luma_blend,
            self.chk_curves, self.sld_curves,
        ]
        for w in widgets:
            try:
                w.blockSignals(True)
            except Exception:
                pass

        try:
            self._hdr_knee_user_locked = True  # recalled knee should stick exactly

            target = float(p.get("target_median", 0.25))
            self.spin_target.setValue(target)
            self.sld_target.setValue(int(round(target * 1000)))

            self.chk_linked.setChecked(bool(p.get("linked", False)))
            self.chk_normalize.setChecked(bool(p.get("normalize", False)))

            bp_sigma = float(p.get("blackpoint_sigma", 5.0))
            self.sld_bp.setValue(int(round(bp_sigma * 100)))
            self.lbl_bp.setText(f"{bp_sigma:.2f}")
            self.chk_no_black_clip.setChecked(bool(p.get("no_black_clip", False)))

            self.chk_hdr.setChecked(bool(p.get("hdr_compress", False)))
            hdr_amt = float(p.get("hdr_amount", 0.15))
            self.sld_hdr_amt.setValue(int(round(hdr_amt * 100)))
            self.lbl_hdr_amt.setText(f"{hdr_amt:.2f}")
            # no knee in the preset: the dialog's own default, target + 0.10, which
            # then follows the target as in a freshly opened dialog
            if "hdr_knee" in p:
                hdr_knee = float(p["hdr_knee"])
            else:
                hdr_knee = float(np.clip(target + 0.10, 0.10, 0.95))
                self._hdr_knee_user_locked = False
            self.sld_hdr_knee.setValue(int(round(hdr_knee * 100)))
            self.lbl_hdr_knee.setText(f"{hdr_knee:.2f}")

            self.chk_luma_only.setChecked(bool(p.get("luma_only", False)))
            luma_mode = str(p.get("luma_mode", "rec709"))
            if self.cmb_luma.findText(luma_mode) >= 0:
                self.cmb_luma.setCurrentText(luma_mode)
            luma_blend = float(p.get("luma_blend", 0.6))
            self.sld_luma_blend.setValue(int(round(luma_blend * 100)))
            self.lbl_luma_blend.setText(f"{luma_blend:.2f}")

            self.chk_curves.setChecked(bool(p.get("apply_curves", False)))
            curves_boost = float(p.get("curves_boost", 0.2))
            self.sld_curves.setValue(int(round(curves_boost * 100)))
            self.lbl_curves_val.setText(f"{curves_boost:.2f}")
        finally:
            for w in widgets:
                try:
                    w.blockSignals(False)
                except Exception:
                    pass

        self._set_match(p.get("match_mode"), p.get("match_reference") or "")

        # Re-apply dependent enable/disable states
        try:
            self.row_bp.setEnabled(not self.chk_no_black_clip.isChecked())
        except Exception:
            pass
        try:
            self.hdr_row.setEnabled(self.chk_hdr.isChecked())
        except Exception:
            pass
        try:
            self.curves_row.setEnabled(self.chk_curves.isChecked())
        except Exception:
            pass
        try:
            luma_on = self.chk_luma_only.isChecked()
            self.cmb_luma.setEnabled(luma_on)
            self.luma_blend_row.setEnabled(luma_on)
            self.chk_linked.setEnabled(not luma_on)
        except Exception:
            pass
        self._sync_match_controls()

        self._schedule_clip_stats()

        # Always preview the recalled parameters immediately, regardless of
        # auto-refresh state, so the user can A/B compare slots right away.
        self._full_timer.start()

    def _save_param_slots(self):
        try:
            s = QSettings()
            import json
            s.setValue("stat_stretch/param_slots", json.dumps(self._param_slots))
        except Exception:
            pass

    def _load_param_slots(self):
        try:
            s = QSettings()
            import json
            raw = s.value("stat_stretch/param_slots", "", type=str)
            if not raw:
                return
            data = json.loads(raw)
            for k, v in data.items():
                slot = int(k)
                if slot in (1, 2, 3) and isinstance(v, dict):
                    self._param_slots[slot] = v
                    btn = getattr(self, f"btn_recall_{slot}", None)
                    if btn is not None:
                        btn.setEnabled(True)
                        btn.setStyleSheet(self._GOLD_STYLE)
                        btn.setToolTip(self.tr("Recall: target={0:.3f}").format(v.get('target_median', 0)))
                    store_btn = getattr(self, f"btn_store_{slot}", None)
                    if store_btn is not None:
                        store_btn.setStyleSheet(self._GOLD_STYLE)
        except Exception:
            pass

    def _on_any_control_changed(self):
        """Called by every control that affects the stretched output."""
        if not self.chk_auto_refresh.isChecked():
            return
        if getattr(self, "_job_running", False):
            # Sliders stay live while a preview runs. Dropping this change left
            # the preview showing the settings from before the drag ended.
            self._preview_pending = True
            return
        t = getattr(self, "_full_timer", None)
        if t is None:
            # A control set during __init__, before the timers exist. With
            # auto-refresh on, __init__ starts the first preview itself once
            # they do, so nothing is lost by skipping this one.
            return
        t.start()

    # ──────────────────────────────────────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _suggest_hdr_knee_from_target(self):
        if getattr(self, "_hdr_knee_user_locked", False):
            return
        t = float(self.spin_target.value())
        knee = float(np.clip(t + 0.10, 0.10, 0.95))
        self.sld_hdr_knee.blockSignals(True)
        self.sld_hdr_knee.setValue(int(round(knee * 100)))
        self.sld_hdr_knee.blockSignals(False)
        self.lbl_hdr_knee.setText(f"{knee:.2f}")

    def _load_settings(self):
        s = QSettings()

        target = float(s.value("stat_stretch/target_median", 0.25))
        self.spin_target.blockSignals(True)
        self.sld_target.blockSignals(True)
        self.spin_target.setValue(target)
        self.sld_target.setValue(int(round(target * 1000)))
        self.spin_target.blockSignals(False)
        self.sld_target.blockSignals(False)

        self.chk_auto_refresh.setChecked(bool(s.value("stat_stretch/auto_refresh", True, type=bool)))
        self.chk_linked.setChecked(bool(s.value("stat_stretch/linked", False, type=bool)))
        self.chk_normalize.setChecked(bool(s.value("stat_stretch/normalize", False, type=bool)))
        self.sld_bp.setValue(int(s.value("stat_stretch/blackpoint_sigma_x100", 500)))
        self.chk_no_black_clip.setChecked(bool(s.value("stat_stretch/no_black_clip", False, type=bool)))
        self.chk_hdr.setChecked(bool(s.value("stat_stretch/hdr_enabled", False, type=bool)))
        self.sld_hdr_amt.setValue(int(s.value("stat_stretch/hdr_amount_x100", 15)))
        self.sld_hdr_knee.setValue(int(s.value("stat_stretch/hdr_knee_x100", 75)))
        self.chk_luma_only.setChecked(bool(s.value("stat_stretch/luma_only", False, type=bool)))
        luma_mode = str(s.value("stat_stretch/luma_mode", "rec709"))
        if self.cmb_luma.findText(luma_mode) >= 0:
            self.cmb_luma.setCurrentText(luma_mode)
        self.sld_luma_blend.setValue(int(s.value("stat_stretch/luma_blend_x100", 60)))
        self.chk_curves.setChecked(bool(s.value("stat_stretch/curves_enabled", False, type=bool)))
        self.sld_curves.setValue(int(s.value("stat_stretch/curves_strength_x100", 20)))

    def _save_settings(self, *_):
        s = QSettings()
        s.setValue("stat_stretch/target_median", float(self.spin_target.value()))
        s.setValue("stat_stretch/auto_refresh", self.chk_auto_refresh.isChecked())
        s.setValue("stat_stretch/linked", self.chk_linked.isChecked())
        s.setValue("stat_stretch/normalize", self.chk_normalize.isChecked())
        s.setValue("stat_stretch/blackpoint_sigma_x100", self.sld_bp.value())
        s.setValue("stat_stretch/no_black_clip", self.chk_no_black_clip.isChecked())
        s.setValue("stat_stretch/hdr_enabled", self.chk_hdr.isChecked())
        s.setValue("stat_stretch/hdr_amount_x100", self.sld_hdr_amt.value())
        s.setValue("stat_stretch/hdr_knee_x100", self.sld_hdr_knee.value())
        s.setValue("stat_stretch/luma_only", self.chk_luma_only.isChecked())
        s.setValue("stat_stretch/luma_mode", self.cmb_luma.currentText())
        s.setValue("stat_stretch/luma_blend_x100", self.sld_luma_blend.value())
        s.setValue("stat_stretch/curves_enabled", self.chk_curves.isChecked())
        s.setValue("stat_stretch/curves_strength_x100", self.sld_curves.value())

    def _restore_window_geometry(self):
        try:
            s = QSettings()
            g = s.value("stat_stretch/window_geometry", None, type=QByteArray)
            if g and isinstance(g, QByteArray) and not g.isEmpty():
                self.restoreGeometry(g)
        except Exception:
            pass

    def _save_window_geometry(self):
        try:
            s = QSettings()
            s.setValue("stat_stretch/window_geometry", self.saveGeometry())
        except Exception:
            pass

    def showEvent(self, e):
        super().showEvent(e)
        if getattr(self, "_geom_restored", False):
            return
        self._geom_restored = True
        QTimer.singleShot(0, self._restore_window_geometry)

    def _show_busy(self, title: str, text: str):
        try:
            self.lbl_busy.setText(text or self.tr("Processing…"))
            self.busy_row.setVisible(True)
            QApplication.processEvents()
        except Exception:
            pass

    def _hide_busy(self):
        try:
            if getattr(self, "busy_row", None) is not None:
                self.busy_row.setVisible(False)
        except Exception:
            pass

    def _set_controls_enabled(self, enabled: bool):
        try:
            self.btn_preview.setEnabled(enabled)
            self.btn_apply.setEnabled(enabled)
            if getattr(self, "btn_reset", None) is not None:
                self.btn_reset.setEnabled(enabled)
            if getattr(self, "btn_clipstats", None) is not None:
                self.btn_clipstats.setEnabled(enabled)
            if enabled and self._match_mode() != "off" and self._match_ref_doc() is None:
                self.btn_preview.setEnabled(False)      # nothing to match yet
                self.btn_apply.setEnabled(False)
        except Exception:
            pass

    def _reset_defaults(self):
        if getattr(self, "_job_running", False):
            return

        DEFAULT_TARGET      = 0.25
        DEFAULT_LINKED      = False
        DEFAULT_NORMALIZE   = False
        DEFAULT_BP_SLIDER   = 500
        DEFAULT_NO_BLACK_CLIP = False
        DEFAULT_HDR_ON      = False
        DEFAULT_HDR_AMT     = 15
        DEFAULT_HDR_KNEE    = 75
        DEFAULT_LUMA_ONLY   = False
        DEFAULT_LUMA_MODE   = "rec709"
        DEFAULT_LUMA_BLEND  = 60
        DEFAULT_CURVES_ON   = False
        DEFAULT_CURVES_STRENGTH = 20

        widgets = [
            self.sld_target, self.spin_target,
            self.chk_linked, self.chk_normalize,
            self.sld_bp, self.chk_no_black_clip,
            self.chk_hdr, self.sld_hdr_amt, self.sld_hdr_knee,
            self.chk_luma_only, self.cmb_luma, self.sld_luma_blend,
            self.chk_curves, self.sld_curves,
        ]
        for w in widgets:
            try:
                w.blockSignals(True)
            except Exception:
                pass

        try:
            self._hdr_knee_user_locked = False
            self.spin_target.setValue(DEFAULT_TARGET)
            self.sld_target.setValue(int(round(DEFAULT_TARGET * 1000)))
            self.chk_linked.setChecked(DEFAULT_LINKED)
            self.chk_normalize.setChecked(DEFAULT_NORMALIZE)
            self.chk_no_black_clip.setChecked(DEFAULT_NO_BLACK_CLIP)
            self.sld_bp.setValue(DEFAULT_BP_SLIDER)
            self.lbl_bp.setText(f"{DEFAULT_BP_SLIDER/100:.2f}")
            self.chk_hdr.setChecked(DEFAULT_HDR_ON)
            self.sld_hdr_amt.setValue(DEFAULT_HDR_AMT)
            self.lbl_hdr_amt.setText(f"{DEFAULT_HDR_AMT/100:.2f}")
            self.sld_hdr_knee.setValue(DEFAULT_HDR_KNEE)
            self.lbl_hdr_knee.setText(f"{DEFAULT_HDR_KNEE/100:.2f}")
            self.chk_luma_only.setChecked(DEFAULT_LUMA_ONLY)
            if DEFAULT_LUMA_MODE:
                self.cmb_luma.setCurrentText(DEFAULT_LUMA_MODE)
            self.sld_luma_blend.setValue(DEFAULT_LUMA_BLEND)
            self.lbl_luma_blend.setText(f"{DEFAULT_LUMA_BLEND/100:.2f}")
            self.chk_curves.setChecked(DEFAULT_CURVES_ON)
            self.sld_curves.setValue(DEFAULT_CURVES_STRENGTH)
            self.lbl_curves_val.setText(f"{DEFAULT_CURVES_STRENGTH/100:.2f}")
        finally:
            for w in widgets:
                try:
                    w.blockSignals(False)
                except Exception:
                    pass

        try:
            self.row_bp.setEnabled(not self.chk_no_black_clip.isChecked())
        except Exception:
            pass
        try:
            self.hdr_row.setEnabled(self.chk_hdr.isChecked())
        except Exception:
            pass
        try:
            self.curves_row.setEnabled(self.chk_curves.isChecked())
        except Exception:
            pass
        try:
            luma_on = self.chk_luma_only.isChecked()
            self.cmb_luma.setEnabled(luma_on)
            self.luma_blend_row.setEnabled(luma_on)
            self.chk_linked.setEnabled(not luma_on)
        except Exception:
            pass

        self._set_match("off")
        self._suggest_hdr_knee_from_target()
        self._save_settings()
        self._populate_initial_preview()
        # That shows the unstretched source (near black for linear data); with
        # auto-refresh on, stretch it at the defaults as __init__ does.
        if self.chk_auto_refresh.isChecked():
            self._full_timer.start()

    # ── Source image ──────────────────────────────────────────────────────────

    def _target_doc(self):
        """The document this operation is bound to.

        A stretch job is pinned to whatever document was active when it started
        (``_job_doc``), so that switching the active view — or a bundle applying
        the same shortcut to many documents in sequence — can't retarget the
        in-flight read or the resulting write. Outside a job this is just the
        live document.
        """
        jd = getattr(self, "_job_doc", None)
        return jd if jd is not None else self.doc

    def _get_source_float(self) -> np.ndarray | None:
        return _source_float(self._target_doc().image)

    # ── Stretch ───────────────────────────────────────────────────────────────

    def _stretch_params(self) -> dict:
        """Collect current UI params into a dict for _run_stretch / _run_stretch_fast."""
        p = dict(
            target_median   = float(self.spin_target.value()),
            linked          = bool(self.chk_linked.isChecked()),
            normalize       = bool(self.chk_normalize.isChecked()),
            apply_curves    = bool(self.chk_curves.isChecked()),
            curves_boost    = float(self.sld_curves.value()) / 100.0,
            blackpoint_sigma= float(self.sld_bp.value()) / 100.0,
            no_black_clip   = bool(self.chk_no_black_clip.isChecked()),
            hdr_compress    = bool(self.chk_hdr.isChecked()),
            hdr_amount      = float(self.sld_hdr_amt.value()) / 100.0,
            hdr_knee        = float(self.sld_hdr_knee.value()) / 100.0,
            luma_only       = bool(self.chk_luma_only.isChecked()),
            luma_mode       = str(self.cmb_luma.currentText()),
            luma_blend      = float(self.sld_luma_blend.value()) / 100.0,
        )
        mode = self._match_mode()
        if mode != "off":
            p.update(match_mode=mode, match_reference=self.cmb_match_ref.currentText() or self._match_missing)
        return p

    def _apply_stretch_to_array(self, imgf: np.ndarray, p: dict, info: dict | None = None) -> np.ndarray | None:
        """Run the stretch on imgf with params dict p (the shared core)."""
        if imgf is None:
            return None
        from setiastro.saspro.tool_cores.stat_stretch import stat_stretch_array
        return stat_stretch_array(imgf, p, info=info)

    def _run_stretch(self) -> np.ndarray | None:
        imgf = self._get_source_float()
        if imgf is None:
            return None
        p = self._stretch_params()
        self._stretch_calls = None
        match = self._job_match
        if match is not None:
            # name the view the job is pinned to, whatever happens to it meanwhile
            p.update(match_mode=match["mode"], match_reference=match["name"])
            info = {}
            out = self._run_match(imgf, p, match, info)
            self._stretch_calls, self._match_solved = info.get("calls", []), info["match"]
        elif getattr(self, "_job_mode", "") == "apply" or getattr(self, "_headless", False):
            # an Apply: note the kernels' black points / medians for the console
            info = {}
            out = self._apply_stretch_to_array(imgf, p, info=info)
            self._stretch_calls = info.get("calls", [])
        else:
            out = self._apply_stretch_to_array(imgf, p)
        self._ran_params = p
        m = self._active_mask_array()
        if m is not None and out is not None:
            base = imgf.astype(np.float32, copy=False)
            out = self._blend_with_mask(base, out, m)
        return out

    def _run_stretch_fast(self) -> np.ndarray | None:
        """Stretch on a downsampled image for quick auto-refresh preview."""
        imgf = self._get_source_float_fast()
        if imgf is None:
            return None
        p = self._stretch_params()
        out = self._apply_stretch_to_array(imgf, p)
        # No mask blending on fast preview (mask would need resizing too — skip for speed)
        return out

    # ── Clip stats ────────────────────────────────────────────────────────────

    def _clip_mode_label(self, imgf: np.ndarray) -> str:
        if imgf.ndim == 2 or (imgf.ndim == 3 and imgf.shape[2] == 1):
            return self.tr("Mono")
        luma_only = bool(getattr(self, "chk_luma_only", None) and self.chk_luma_only.isChecked())
        if luma_only:
            return self.tr("Luma-only (L ≤ bp)")
        linked = bool(getattr(self, "chk_linked", None) and self.chk_linked.isChecked())
        if linked:
            return self.tr("Linked (L ≤ bp)")
        return self.tr("Unlinked (any channel ≤ bp)")

    def _do_clip_stats(self):
        doc = self._target_doc()
        src = getattr(doc, "image", None) if doc is not None else None
        if src is None or np.asarray(src).size == 0:
            self.lbl_clipstats.setText(self.tr(
                "No image loaded. Open an image (File > Open), then click its window so it is the active image."))
            return
        if self._match_mode() == "statistics":
            self._show_match_clip_stats()
            return
        if thread_running(getattr(self, "_clip_thread", None)):
            self._clip_job_pending = True          # re-run with the latest settings
            return
        snap = dict(
            sig=float(self.sld_bp.value()) / 100.0,
            no_black_clip=bool(self.chk_no_black_clip.isChecked()),
            luma_only=bool(getattr(self, "chk_luma_only", None) and self.chk_luma_only.isChecked()),
            linked=bool(getattr(self, "chk_linked", None) and self.chk_linked.isChecked()),
        )
        thr = _ClipStatsJob(np.asarray(src), snap, self._active_mask_array())
        thr.done.connect(self._on_clip_stats_done)
        thr.finished.connect(self._on_clip_stats_finished)
        self._clip_thread = thr
        start_owned_thread(thr)

    def _show_match_clip_stats(self):
        """With Match statistics the black point is the solved one: shown with each preview."""
        m = self._match_info
        if m is None:
            self.lbl_clipstats.setText(self.tr("The black point is worked out by the match. Its numbers come with the preview."))
            return
        bp = m["black_point"]
        self.lbl_clipstats.setText(self.tr(
            "Black point from the match: {0}. At or below it: {1:.2f}% of the values (black in the reference: {2:.2f}%).").format(
            " / ".join(f"{v:.6f}" for v in bp), 100.0 * m["black_share"], 100.0 * m["reference_black_share"]))

    def _on_clip_stats_finished(self):
        if getattr(self, "_clip_job_pending", False):
            self._clip_job_pending = False
            self._do_clip_stats()

    def _on_clip_stats_done(self, res):
        if self._match_mode() == "statistics":     # switched on while it ran
            self._show_match_clip_stats()
            return
        snap, nums = res
        if nums is None:
            self.lbl_clipstats.setText(self.tr(
                "No image loaded. Open an image (File > Open), then click its window so it is the active image."))
            return
        if isinstance(nums, Exception):
            self.lbl_clipstats.setText(self.tr("Clip stats failed: {0}").format(nums))
            return
        bp, bp3, clipped_count, total, masked = nums
        no_black_clip, luma_only, linked = snap["no_black_clip"], snap["luma_only"], snap["linked"]
        is_mono = snap["ndim"] == 2 or (snap["ndim"] == 3 and snap["nch"] == 1)
        pct = 100.0 * clipped_count / max(1, total)

        masked_note = ""
        if masked is not None:
            aff_clip, aff_total = masked
            aff_pct = 100.0 * aff_clip / max(1, aff_total)
            masked_note = self.tr(" | masked area: {0:,}/{1:,} ({2:.4f}%)").format(aff_clip, aff_total, aff_pct)

        if is_mono:
            mode_lbl = self.tr("Mono")
        elif luma_only:
            mode_lbl = self.tr("Luma-only (L ≤ bp)")
        elif linked:
            mode_lbl = self.tr("Linked (L ≤ bp)")
        else:
            mode_lbl = self.tr("Unlinked (any channel ≤ bp)")

        if no_black_clip:
            if is_mono:
                bp_text = self.tr("min={0:.6f}").format(float(bp))
            else:
                if luma_only or linked:
                    bp_text = self.tr("L min={0:.6f}").format(float(bp))
                else:
                    bp_text = self.tr(
                        "R min={0:.6f}, G min={1:.6f}, B min={2:.6f}"
                    ).format(float(bp3[0]), float(bp3[1]), float(bp3[2]))
            self.lbl_clipstats.setText(
                self.tr("Black clipping disabled ({0}). Threshold={1}: "
                        "{2:,}/{3:,} pixels ({4:.4f}%)").format(
                            mode_lbl, bp_text, clipped_count, total, pct) + masked_note
            )
            return

        if (snap["ndim"] == 3 and snap["nch"] == 3) and not (luma_only or linked):
            bp_disp = self.tr("R={0:.6f}, G={1:.6f}, B={2:.6f}").format(
                float(bp3[0]), float(bp3[1]), float(bp3[2]))
        else:
            bp_disp = f"{float(bp):.6f}"

        self.lbl_clipstats.setText(
            self.tr("Black clip ({0}) @ {1}: "
                    "{2:,}/{3:,} pixels ({4:.4f}%)").format(
                        mode_lbl, bp_disp, clipped_count, total, pct) + masked_note
        )

    # ── Job management ────────────────────────────────────────────────────────

    def _start_stretch_job(self, mode: str):
        if getattr(self, "_job_running", False):
            return

        # Stop auto-refresh timer while full job runs
        self._full_timer.stop()

        match = None
        if self._match_mode() != "off":
            self._refresh_match_refs()      # names and views as they are now
            match = self._match_request()
            if match is None:               # never a plain stretch in its place
                self._update_match_status()
                self._populate_initial_preview()
                return
        self._job_match = match
        self._ran_params = None

        self._job_running = True
        self._job_mode = mode
        # Pin this job to the current target document. Any active-doc change or
        # bundle sweep after this point can't retarget the read below or the
        # write in _apply_out_to_doc — both go through _target_doc()/_job_doc.
        self._job_doc = self.doc
        if mode == "preview":
            # same_pixels, not `is`: a preview tab's .image is a new slice
            # of its parent on every read.
            self._job_image = self.doc.image
            if not same_pixels(self._job_image, self._preview_source):
                self._populate_initial_preview()

        self._set_controls_enabled(False)
        self._show_busy(
            "Statistical Stretch",
            self.tr("Processing preview…") if mode == "preview" else self.tr("Applying stretch…")
        )

        self._thread = QThread(self._main)
        self._worker = _StretchWorker(self)
        self._worker.moveToThread(self._thread)

        self._thread.started.connect(self._worker.run)
        self._worker.finished.connect(self._on_stretch_done)
        self._worker.finished.connect(self._thread.quit)
        self._worker.finished.connect(self._worker.deleteLater)
        self._thread.finished.connect(self._thread.deleteLater)

        self._thread.start()

    # ── Preview zoom ──────────────────────────────────────────────────────────

    def _apply_current_zoom(self):
        if self._preview_qimg is None:
            return
        if self._fit_mode:
            self._fit_preview()
        else:
            self._update_preview_scaled()

    def _fit_preview(self):
        if self._preview_qimg is None:
            return
        vp = self.preview_scroll.viewport().size()
        if vp.width() <= 1 or vp.height() <= 1:
            return
        iw, ih = self._preview_qimg.width(), self._preview_qimg.height()
        if iw <= 0 or ih <= 0:
            return
        sx = vp.width()  / iw
        sy = vp.height() / ih
        self._preview_scale = max(1e-6, min(sx, sy))
        self._fit_mode = True
        self._update_preview_scaled()

    def _preview_ratio(self):
        if self._preview_qimg is None:
            return 1.0
        return self._preview_qimg.width() / self._target_doc().image.shape[1]

    def _source_zoom(self):
        return self._preview_scale * self._preview_ratio()

    def _reduced_preview(self):
        return self._preview_ratio() < 0.999

    def _zoom_reset_100(self):
        if self._preview_qimg is None:
            return
        target = 1.0 / self._preview_ratio()
        self._zoom_at(target / self._preview_scale,
                      self.preview_scroll.viewport().rect().center())

    def _zoom_by(self, factor: float):
        vp = self.preview_scroll.viewport()
        center = vp.rect().center()
        self._zoom_at(factor, center)

    def _zoom_at(self, factor: float, vp_pos):
        if self._preview_qimg is None:
            return
        old_scale = float(self._preview_scale)
        hsb = self.preview_scroll.horizontalScrollBar()
        vsb = self.preview_scroll.verticalScrollBar()
        cx = hsb.value() + int(vp_pos.x())
        cy = vsb.value() + int(vp_pos.y())
        ix = cx / old_scale
        iy = cy / old_scale
        self._fit_mode = False
        ceiling = max(old_scale, 8.0 / self._preview_ratio())
        new_scale = max(1e-6, min(old_scale * float(factor), ceiling))
        self._preview_scale = new_scale
        self._update_preview_scaled()
        ncx = int(ix * new_scale)
        ncy = int(iy * new_scale)
        hsb.setValue(ncx - int(vp_pos.x()))
        vsb.setValue(ncy - int(vp_pos.y()))

    # ── Mask helpers ──────────────────────────────────────────────────────────

    def _active_mask_array(self) -> np.ndarray | None:
        try:
            doc = self._target_doc()
            mid = getattr(doc, "active_mask_id", None)
            if not mid:
                return None
            layer = getattr(doc, "masks", {}).get(mid)
            if layer is None:
                return None
            m = np.asarray(getattr(layer, "data", None))
            if m is None or m.size == 0:
                return None
            if m.ndim == 3 and m.shape[2] == 1:
                m = m[..., 0]
            elif m.ndim == 3:
                m = (0.2126*m[..., 0] + 0.7152*m[..., 1] + 0.0722*m[..., 2])
            orig = m
            if orig.dtype.kind in "ui":
                m = orig.astype(np.float32) / float(np.iinfo(orig.dtype).max)
            else:
                m = orig.astype(np.float32, copy=False)
            m = np.clip(m, 0.0, 1.0)
            th, tw = doc.image.shape[:2]
            sh, sw = m.shape[:2]
            if (sh, sw) != (th, tw):
                yi = (np.linspace(0, sh-1, th)).astype(np.int32)
                xi = (np.linspace(0, sw-1, tw)).astype(np.int32)
                m = m[yi][:, xi]
            opacity = float(getattr(layer, "opacity", 1.0) or 1.0)
            if opacity < 1.0:
                m *= opacity
            return m
        except Exception:
            return None

    def _blend_with_mask(self, base: np.ndarray, out: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if out.ndim == 3 and out.shape[2] == 3:
            m = mask[..., None]
        else:
            m = mask
        return base * (1.0 - m) + out * m

    # ── Slots ─────────────────────────────────────────────────────────────────

    def _populate_initial_preview(self):
        self._comparison.release()
        self._preview_source = self.doc.image
        src = _source_float(self._preview_source)
        self._before_preview = self._render_preview_image(src)
        if self._before_preview is not None:
            self._keep_zoom_for(self._before_preview[1])
            self._last_preview, self._preview_qimg = self._before_preview
        else:
            self._last_preview = self._preview_qimg = None
        if self._preview_qimg is None:
            self.preview_label.clear()
        else:
            self._apply_current_zoom()
        try:
            self.lbl_clipstats.setText(self.tr("Calculating clip stats…"))
        except Exception:
            pass
        try:
            self._schedule_clip_stats()
        except Exception:
            pass

    def _do_preview(self):
        self._start_stretch_job("preview")

    def _do_apply(self):
        if not getattr(self, "_job_running", False) and self._reference_looks_linear():
            if QMessageBox.question(
                    self, self.tr("Match to reference"),
                    self.tr("'{0}' looks linear (not stretched yet), so the result will be almost black.\n\n"
                            "Apply anyway?").format(self.cmb_match_ref.currentText()),
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
                return
        self._start_stretch_job("apply")

    def _on_active_doc_changed(self, doc):
        # A headless apply (a dropped preset / a bundle sweep) is pinned to the
        # target document it was created for. It must NOT re-point itself at
        # whatever view happens to be active — otherwise the async stretch job
        # reads/writes the wrong image (e.g. every bundle frame gets overwritten
        # with the stretch of the currently-active view).
        if getattr(self, "_headless", False):
            return
        if doc is None or getattr(doc, "image", None) is None:
            return
        if doc is self.doc and same_pixels(doc.image, self._preview_source):
            return
        self.doc = doc
        if self._match_mode() != "off":
            self._refresh_match_refs()      # the active view is never its own reference
            self._match_info = None
            self._update_match_status()
        self._populate_initial_preview()
        try:
            self._schedule_clip_stats()
        except Exception:
            pass
        # That shows the unstretched new view (near black for linear data):
        # with auto-refresh on, stretch it as a control change would.
        self._on_any_control_changed()

    def _set_preview_pixmap(self, arr: np.ndarray):
        rendered = self._render_preview_image(arr)
        if rendered is None:
            self._last_preview = self._preview_qimg = None
            self.preview_label.clear()
            return
        self._keep_zoom_for(rendered[1])
        self._last_preview, self._preview_qimg = rendered
        self._apply_current_zoom()

    @staticmethod
    def _render_preview_image(vis):
        if vis is None or vis.size == 0:
            return None

        # Mono is converted to 8-bit first and its bytes replicated to RGB:
        # same bytes as stacking the floats, without a 3x float copy of the
        # frame on the GUI thread.
        vis3 = vis[..., 0] if (vis.ndim == 3 and vis.shape[2] == 1) else vis

        if vis3.dtype == np.uint8:
            buf8 = vis3
        elif vis3.dtype == np.uint16:
            buf8 = (vis3.astype(np.float32) / 65535.0 * 255.0).clip(0, 255).astype(np.uint8)
        else:
            buf8 = (np.clip(vis3, 0.0, 1.0) * 255.0).astype(np.uint8)
        if buf8.ndim == 2:
            try:   # same bytes as np.repeat, which holds the GIL ~0.4 s on 26 MP
                import cv2
                buf8 = cv2.cvtColor(np.ascontiguousarray(buf8), cv2.COLOR_GRAY2RGB)
            except Exception:
                buf8 = np.repeat(buf8[..., None], 3, axis=2)

        buf8 = np.ascontiguousarray(buf8)
        h, w, _ = buf8.shape
        bytes_per_line = buf8.strides[0]

        ptr = sip.voidptr(buf8.ctypes.data)
        qimg = QImage(ptr, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        return buf8, qimg

    def _keep_zoom_for(self, qimg):
        """A preview of another resolution keeps the same on-screen zoom."""
        if self._preview_qimg is not None and not self._fit_mode and qimg.width() > 0:
            self._preview_scale *= self._preview_qimg.width() / qimg.width()

    def _apply_out_to_doc(self, out: np.ndarray):
        """Commit an already-masked result through the shared apply step."""
        from setiastro.saspro.ops.apply_result import apply_result
        from setiastro.saspro.tool_cores.stat_stretch import SPEC
        doc = self._target_doc()
        # the settings the result was made with: the sliders stay live while it runs
        p = self._ran_params or self._stretch_params()
        self._ran_params = None
        masked = self._active_mask_array() is not None
        calls, self._stretch_calls = getattr(self, "_stretch_calls", None) or [], None
        from setiastro.saspro.ops.tool_registry import ToolContext
        tc = ToolContext(info={"calls": calls},
                         is_mono=out.ndim == 2 or (out.ndim == 3 and out.shape[2] == 1),
                         warn=getattr(self.parent(), "_log", None) or (lambda msg: None))
        match = self._job_match
        if match is not None:
            from setiastro.saspro.tool_cores.stat_stretch import note_match
            note_match(tc, self._match_solved, match["name"])
            StatisticalStretchDialog._last_match = (match["mode"], match["doc"])
        apply_result(doc, out, spec=SPEC, params=p, tc=tc, main=self.parent(), masked=masked,
                     record_replay=not bool(getattr(self, "_suppress_replay_record", False)))

        if not self._headless and self.isVisible():
            self._save_window_geometry()
        self.close()

    @pyqtSlot(object, str)
    def _on_stretch_done(self, out, err: str):
        if sip.isdeleted(self):
            return

        self._hide_busy()
        self._set_controls_enabled(True)
        self._job_running = False
        rerun_preview = (bool(getattr(self, "_preview_pending", False))
                         and getattr(self, "_job_mode", "") == "preview")
        rerun_clip = bool(getattr(self, "_clip_pending", False))
        self._preview_pending = False
        self._clip_pending = False

        try:
            if self._job_mode == "preview":
                if self._job_doc is not self.doc:
                    return
                cur = self.doc.image
                if not same_pixels(self._job_image, cur):
                    if not same_pixels(self._preview_source, cur):
                        self._populate_initial_preview()
                    return
            if err:
                QMessageBox.warning(self, self.tr("Stretch failed"), err)
                return

            if out is None:
                from setiastro.saspro.widgets.action_prompt import offer_open_image
                offer_open_image(self, self.tr("No image"))
                return

            if getattr(self, "_job_mode", "") == "preview":
                self._set_preview_pixmap(out)
                if self._job_match is not None and self._match_mode() == self._job_match["mode"]:
                    self._match_info = self._match_solved
                    self._update_match_status()
                    if self._job_match["mode"] == "statistics":
                        self._show_match_clip_stats()
                return

            self._apply_out_to_doc(out)
        finally:
            # Release the pin so later interactive edits use the live document.
            self._job_doc = self._job_image = self._job_match = None
            if not sip.isdeleted(self) and getattr(self, "_pending_close", False):
                # Closed while the job ran: closeEvent only hid the window. Close
                # it now (preview jobs too), which also unhooks the view follow.
                self._pending_close = False
                self.close()
            # Changes made while the job ran (queued above, never dropped).
            elif (not sip.isdeleted(self) and self.isVisible()):
                if rerun_clip:
                    self._schedule_clip_stats()
                if rerun_preview and self.chk_auto_refresh.isChecked():
                    self._full_timer.start()

    def closeEvent(self, ev):
        if getattr(self, "_job_running", False):
            self._pending_close = True
            try:
                self._hide_busy()
            except Exception:
                pass
            try:
                self.hide()
            except Exception:
                pass
            ev.ignore()
            return

        self._match_shutdown()
        # Stop all timers
        for t in ("_full_timer", "_clip_timer"):
            try:
                timer = getattr(self, t, None)
                if timer is not None:
                    timer.stop()
            except Exception:
                pass

        try:
            if self._follow_conn and hasattr(self._main, "currentDocumentChanged"):
                self._main.currentDocumentChanged.disconnect(self._on_active_doc_changed)
        except Exception:
            pass
        if not self._headless and self.isVisible():
            self._save_window_geometry()
        super().closeEvent(ev)

    def _can_compare(self):
        return (self._before_preview is not None and self._preview_qimg is not None
                and self._preview_qimg is not self._before_preview[1]
                and self._preview_qimg.size() == self._before_preview[1].size())

    def _show_before(self, _before):
        self._update_preview_scaled()

    def _update_preview_scaled(self):
        if self._preview_qimg is None:
            self.preview_label.clear()
            return
        sw = max(1, int(self._preview_qimg.width()  * self._preview_scale))
        sh = max(1, int(self._preview_qimg.height() * self._preview_scale))
        qimg = (self._before_preview[1]
                if self._comparison.held and self._can_compare() else self._preview_qimg)
        scaled = qimg.scaled(
            sw, sh,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        self.preview_label.setPixmap(QPixmap.fromImage(scaled))
        self.preview_label.resize(scaled.size())

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        if self._fit_mode:
            self._fit_preview()

    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.Type.Wheel and obj is self.preview_scroll.viewport():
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
                factor = base_factor if dy > 0 else (1.0 / base_factor)
            else:
                dy = ev.angleDelta().y()
                if dy == 0:
                    ev.accept()
                    return True
                ctrl_down = bool(ev.modifiers() & Qt.KeyboardModifier.ControlModifier)
                step = 1.25 if ctrl_down else 1.15
                factor = step if dy > 0 else (1.0 / step)
            self._zoom_at(factor, ev.position())
            ev.accept()
            return True

        if obj is self.preview_scroll.viewport():
            if ev.type() == QEvent.Type.MouseButtonPress:
                if ev.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton):
                    self._panning = True
                    self._pan_last = ev.globalPosition().toPoint()
                    self.preview_scroll.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
                    return True
            elif ev.type() == QEvent.Type.MouseMove and self._panning:
                pos = ev.globalPosition().toPoint()
                delta = pos - self._pan_last
                self._pan_last = pos
                self.preview_scroll.horizontalScrollBar().setValue(
                    self.preview_scroll.horizontalScrollBar().value() - delta.x()
                )
                self.preview_scroll.verticalScrollBar().setValue(
                    self.preview_scroll.verticalScrollBar().value() - delta.y()
                )
                return True
            elif ev.type() == QEvent.Type.MouseButtonRelease and self._panning:
                if ev.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton):
                    self._panning = False
                    self._pan_last = None
                    self.preview_scroll.viewport().unsetCursor()
                    return True

        return super().eventFilter(obj, ev)

def open_stat_stretch_with_preset(main_window, preset: dict | None = None):
    # Resolve the active document the same way the toolbar opener does, so a
    # double-clicked shortcut seeds onto the image the user is looking at.
    doc = None
    try:
        sw = main_window.mdi.activeSubWindow()
        if sw is not None:
            w = sw.widget()
            doc = getattr(w, "document", None)
    except Exception:
        doc = None
    if doc is None:
        dm = getattr(main_window, "doc_manager", getattr(main_window, "docman", None))
        if dm is not None:
            doc = (dm.get_active_document() if hasattr(dm, "get_active_document")
                   else getattr(dm, "active_document", None))
    if doc is None:
        # no image: offer File > Open, then carry on with the preset
        prompt = getattr(main_window, "_prompt_open_image", None)
        if callable(prompt) and prompt():
            return open_stat_stretch_with_preset(main_window, preset)
        return

    from setiastro.saspro.stat_stretch import StatisticalStretchDialog
    dlg = StatisticalStretchDialog(main_window, doc)
    try:
        from setiastro.saspro.resources import statstretch_path
        dlg.setWindowIcon(QIcon(statstretch_path))
    except Exception:
        pass
    dlg.resize(980, 620)
    try:
        dlg.seed_from_preset(preset or {})
    except Exception:
        pass
    dlg.show(); dlg.raise_(); dlg.activateWindow()


# ─────────────────────────────────────────────────────────────────────────────
def apply_stat_stretch_preset_to_doc(parent, doc, preset: dict | None = None):
    """
    Headless Statistical Stretch on a specific document, synchronous and pinned
    to `doc` (no async job, no following the active view, no dialog or thread
    left behind). What shortcuts, drops and the command-line tool run.

    The WHOLE preset is applied (the schema of _stretch_params, which is what
    shortcuts store): keys it omits take the tool defaults, not whatever the
    dialog was last left at, so every machine gives the same result.
    seed_from_preset blocks signals, so the user's saved dialog settings are
    untouched. Needs a QApplication; `parent` may be any QWidget or None.

    A preset with a match (match_mode, match_reference) looks its reference up among
    `parent`'s open views by name, or reads it from a file. Without it nothing is
    stretched: ToolFailed says why.
    """
    from setiastro.saspro.ops.apply_result import run_core_on_document
    from setiastro.saspro.ops.tool_registry import ToolContext
    from setiastro.saspro.tool_cores.stat_stretch import SPEC
    from setiastro.saspro.imageops.stretch_match import normalize_mode
    preset = dict(preset or {}) or {"target_median": 0.25}
    tc = ToolContext(warn=getattr(parent, "_log", None) or (lambda msg: None))
    if normalize_mode(preset.get("match_mode")) != "off":
        tc.settings["match_reference_image"] = _reference_for_preset(parent, doc, preset.get("match_reference"))
    run_core_on_document(SPEC, doc, preset, tc, main=parent)
