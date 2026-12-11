#saspro/remove_green.py
from __future__ import annotations
import numpy as np

from PyQt6.QtCore import Qt, QCoreApplication, QT_TRANSLATE_NOOP
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QLabel, QSlider, QHBoxLayout,
    QPushButton, QMessageBox, QCheckBox, QComboBox
)
try:
    import cv2
except Exception:
    cv2 = None

# ---------- utils (now imported from shared location) ----------
from setiastro.saspro.widgets.image_utils import (
    to_float01 as _to_float01,
    extract_mask_from_document as _active_mask_array_from_doc
)
from setiastro.saspro.help_support import make_help_button
from setiastro.saspro.widgets.factory_reset import (
    make_reset_button, snapshot_controls, restore_controls)


def _tr(text: str) -> str:
    return QCoreApplication.translate("RemoveGreen", text)

def _ensure_rgb(arr: np.ndarray) -> np.ndarray | None:
    """Return float32 RGB [0..1] or None if impossible."""
    a = _to_float01(arr)
    if a.ndim == 2:
        return None
    if a.ndim == 3 and a.shape[2] == 1:
        return None
    if a.ndim == 3 and a.shape[2] >= 3:
        return a[..., :3].astype(np.float32, copy=False)
    return None

# ---------- SCNR core (with modes + preserve lightness) ----------
_SCNR_MODE_LABELS = {
    "avg": QT_TRANSLATE_NOOP("RemoveGreen", "Average of other two"),
    "max": QT_TRANSLATE_NOOP("RemoveGreen", "Max of other two"),
    "min": QT_TRANSLATE_NOOP("RemoveGreen", "Min of other two"),
}
_CHANNEL_INDEX = {"R": 0, "G": 1, "B": 2}
_CHANNEL_LABELS = {
    "R": QT_TRANSLATE_NOOP("RemoveGreen", "Red"),
    "G": QT_TRANSLATE_NOOP("RemoveGreen", "Green"),
    "B": QT_TRANSLATE_NOOP("RemoveGreen", "Blue"),
    "C": QT_TRANSLATE_NOOP("RemoveGreen", "Cyan"),
    "M": QT_TRANSLATE_NOOP("RemoveGreen", "Magenta"),
    "Y": QT_TRANSLATE_NOOP("RemoveGreen", "Yellow"),
}
from setiastro.saspro.tool_cores.remove_green import (   # noqa: E402  (the shared core, re-exported)
    apply_scnr_rgb as _apply_scnr_rgb, compute_neutral as _compute_neutral,
    CMY_TO_RGB as _CMY_TO_RGB, VALID_CHANNELS as _VALID_CHANNELS,
)

# ---------- headless core ----------
def remove_green_headless(
    doc,
    amount: float = 1.0,
    mode: str = "avg",
    preserve_lightness: bool = True,
    channel: str = "G",
):
    """
    Run SCNR on doc.image (RGB only), blend with active mask if present, push as undoable edit.
    """
    _dbg = np.asarray(getattr(doc, "image", None))
    print(f"[RG headless] shape={getattr(_dbg, 'shape', None)} "
          f"amount={amount} mode={mode} channel={channel} preserve={preserve_lightness}")
    if doc is None or getattr(doc, "image", None) is None:
        return

    src = np.asarray(doc.image)
    if _ensure_rgb(src) is None:
        try:
            doc.apply_edit(src.astype(np.float32, copy=False),
                           metadata={"step_name": "Remove Green (no-op non-RGB)"},
                           step_name="Remove Green")
        except Exception:
            pass
        return

    from setiastro.saspro.ops.tool_registry import ToolContext
    from setiastro.saspro.tool_cores._doc_mask import run_core_with_legacy_mask
    from setiastro.saspro.tool_cores.remove_green import SPEC
    run_core_with_legacy_mask(SPEC, doc, {"amount": amount, "mode": mode,
                                          "preserve_lightness": preserve_lightness,
                                          "channel": channel}, ToolContext(), resize=True)


from setiastro.saspro.console_lines import _describe_scnr   # noqa: F401  (Qt-free, shared with the tool core)

# ---------- dialog ----------
class RemoveGreenDialog(QDialog):
    def __init__(self, main, doc, parent=None):
        super().__init__(parent)
        self.main = main
        self.doc = doc
        self.setWindowTitle(self.tr("Remove Green (SCNR)"))
        self.setWindowFlag(Qt.WindowType.Window, True)
        import platform
        if platform.system() == "Darwin":
            self.setWindowFlag(Qt.WindowType.Tool, True)  
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setModal(False)
        self._build_ui()

    def _build_ui(self):
        lay = QVBoxLayout(self)

        # target channel
        row_ch = QHBoxLayout()
        tip_ch = self.tr(
            "The color cast to remove. Green is classic SCNR; Red, Blue, Cyan, "
            "Magenta or Yellow remove a cast of that color the same way.")
        lbl_ch = QLabel(self.tr("Target channel:"))
        lbl_ch.setToolTip(tip_ch)
        row_ch.addWidget(lbl_ch)
        self.channel_box = QComboBox()
        self.channel_box.setToolTip(tip_ch)
        self.channel_box.addItem(self.tr("Green"),   userData="G")
        self.channel_box.addItem(self.tr("Red"),     userData="R")
        self.channel_box.addItem(self.tr("Blue"),    userData="B")
        self.channel_box.addItem(self.tr("Magenta"), userData="M")
        self.channel_box.addItem(self.tr("Cyan"),    userData="C")
        self.channel_box.addItem(self.tr("Yellow"),  userData="Y")
        self.channel_box.setCurrentIndex(0)
        row_ch.addWidget(self.channel_box)
        row_ch.addStretch(1)
        lay.addLayout(row_ch)

        tip_amt = self.tr(
            "How much of the target color's excess over neutral to remove, 0 to 1. "
            "1.00 removes all of it (default); lower it to keep some genuine "
            "color, such as strong OIII green.")
        lbl_amt = QLabel(self.tr("Select the amount to suppress:"))
        lbl_amt.setToolTip(tip_amt)
        lay.addWidget(lbl_amt)

        # amount
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 100)
        self.slider.setValue(100)
        self.slider.setTickInterval(10)
        self.slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.slider.setToolTip(tip_amt)
        self.value_label = QLabel(self.tr("Amount: {0:.2f}").format(1.00))
        self.value_label.setToolTip(tip_amt)
        self.slider.valueChanged.connect(lambda v: self.value_label.setText(self.tr("Amount: {0:.2f}").format(v/100.0)))
        lay.addWidget(self.slider)
        lay.addWidget(self.value_label)

        # mode dropdown
        row_mode = QHBoxLayout()
        tip_mode = self.tr(
            "What counts as neutral, built from the other two channels. Average "
            "(default) suits most images; Max removes less and protects truly "
            "colored objects; Min removes the most.")
        lbl_mode = QLabel(self.tr("Neutral mode:"))
        lbl_mode.setToolTip(tip_mode)
        row_mode.addWidget(lbl_mode)
        self.mode_box = QComboBox()
        self.mode_box.setToolTip(tip_mode)
        # order: avg (default), max, min
        self.mode_box.addItem(_tr(_SCNR_MODE_LABELS["avg"]), userData="avg")
        self.mode_box.addItem(_tr(_SCNR_MODE_LABELS["max"]), userData="max")
        self.mode_box.addItem(_tr(_SCNR_MODE_LABELS["min"]), userData="min")
        self.mode_box.setCurrentIndex(0)
        row_mode.addWidget(self.mode_box)
        row_mode.addStretch(1)
        lay.addLayout(row_mode)

        # preserve lightness
        self.cb_preserve = QCheckBox(self.tr("Preserve lightness"))
        self.cb_preserve.setChecked(True)
        self.cb_preserve.setToolTip(self.tr(
            "Rescales each pixel so its brightness stays the same after the color "
            "is removed, without clipping highlights. Turn off for plain SCNR, "
            "which also darkens the treated pixels."))
        lay.addWidget(self.cb_preserve)

        # status label (cleared on any parameter change, set on Apply)
        self.status_label = QLabel("")
        self.status_label.setStyleSheet("color: #4caf50; font-weight: bold;")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.status_label)

        # clear status whenever the user changes anything
        self.slider.valueChanged.connect(lambda _=None: self.status_label.clear())
        self.mode_box.currentIndexChanged.connect(lambda _=None: self.status_label.clear())
        self.channel_box.currentIndexChanged.connect(lambda _=None: self.status_label.clear())
        self.cb_preserve.toggled.connect(lambda _=None: self.status_label.clear())

        # buttons
        row = QHBoxLayout()
        btn_apply = QPushButton(self.tr("Apply")); btn_apply.clicked.connect(self._apply)
        btn_cancel= QPushButton(self.tr("Cancel")); btn_cancel.clicked.connect(self.reject)
        btn_reset = make_reset_button(self); btn_reset.clicked.connect(self._reset_to_factory)
        row.addStretch(1); row.addWidget(btn_apply); row.addWidget(btn_reset); row.addWidget(btn_cancel)
        lay.addLayout(row)

        # --- preset drag handle (grip) ---
        try:
            from PyQt6.QtGui import QIcon
            from setiastro.saspro.shortcuts import PresetDragHandle
            try:
                from setiastro.saspro.resources import green_path
                _grip_icon = QIcon(green_path)
            except Exception:
                _grip_icon = QIcon()
            drag_row = QHBoxLayout()
            drag_row.setContentsMargins(0, 0, 0, 0)
            self.preset_drag_handle = PresetDragHandle(
                "remove_green", self.get_preset, icon=_grip_icon,
                tooltip=self.tr(
                    "Drag to the canvas to create a Remove Green (SCNR) shortcut "
                    "with these exact settings.\n"
                    "Drop directly on an image to apply them headlessly."
                ),
                parent=self,
            )
            drag_row.addWidget(self.preset_drag_handle)
            self.btn_help = make_help_button("remove_green", self)
            drag_row.addStretch(1)
            drag_row.addWidget(self.btn_help)
            lay.addLayout(drag_row)
            
        except Exception:
            pass

        self.resize(460, 220)
        self._factory = snapshot_controls(self)     # before any preset seeds the controls

    def _reset_to_factory(self):
        restore_controls(self._factory)

    def set_amount(self, amt: float):
        try:
            self.slider.setValue(int(round(max(0.0, min(1.0, float(amt))) * 100)))
        except Exception:
            pass

    def set_mode(self, mode: str | None):
        m = (mode or "avg").lower()
        idx = {"avg":0, "max":1, "min":2}.get(m, 0)
        try:
            self.mode_box.setCurrentIndex(idx)
        except Exception:
            pass

    def set_channel(self, channel: str | None):
        c = (channel or "G").upper()
        idx = {"G": 0, "R": 1, "B": 2, "M": 3, "C": 4, "Y": 5}.get(c, 0)
        try:
            self.channel_box.setCurrentIndex(idx)
        except Exception:
            pass

    def set_preserve_lightness(self, preserve: bool | None):
        try:
            self.cb_preserve.setChecked(True if preserve is None else bool(preserve))
        except Exception:
            pass

    # -------- preset emit (grip) --------
    def get_preset(self) -> dict:
        """Emit current state as the SCNR preset schema (inverse of seed_from_preset).
        Mirrors exactly what _apply records for Replay Last."""
        return {
            "amount": float(self.slider.value() / 100.0),
            "mode": str(self.mode_box.currentData() or "avg"),
            "preserve_lightness": bool(self.cb_preserve.isChecked()),
            "channel": str(self.channel_box.currentData() or "G"),
        }

    # -------- preset seed (double-click open) --------
    def seed_from_preset(self, p: dict | None):
        """Inverse of get_preset. Reuses the set_* helpers (which handle the /100
        amount divisor). Accepts legacy key aliases like the existing opener does."""
        p = dict(p or {})
        amt = p.get("amount", p.get("strength", p.get("value", None)))
        if amt is not None:
            self.set_amount(float(amt))
        self.set_mode(str(p.get("mode", p.get("neutral_mode", "avg"))))
        self.set_channel(str(p.get("channel", p.get("target_channel", "G"))))
        self.set_preserve_lightness(p.get("preserve_lightness", p.get("preserve", True)))
        try:
            self.status_label.clear()
        except Exception:
            pass

    def _apply(self):
        # Resolve the target now: the dialog stays open, so the user may have
        # switched to another image since it opened or since the last Apply.
        self._refresh_document_from_active()
        if self.doc is None or getattr(self.doc, "image", None) is None:
            from setiastro.saspro.widgets.action_prompt import offer_open_image
            offer_open_image(self, self.tr("Remove Green"))
            return

        amount   = self.slider.value() / 100.0
        mode     = self.mode_box.currentData() or "avg"
        preserve = self.cb_preserve.isChecked()
        channel  = self.channel_box.currentData() or "G"

        # Build a preset dict so headless + replay use the same schema
        preset = {
            "amount": float(amount),
            "mode":   str(mode),
            "preserve_lightness": bool(preserve),
            "channel": str(channel),
        }

        # Apply to this doc
        remove_green_headless(self.doc, amount=amount, mode=mode,
                              preserve_lightness=preserve, channel=channel)

        # Log + record for Replay Last Action (if main supports it)
        if hasattr(self.main, "_log"):
            self.main._log(
                f"SCNR (channel={channel}): amount={amount:.2f}, mode={mode}, "
                f"preserve_lightness={preserve}"
            )

        try:
            # stash last headless-style command
            self.main._last_headless_command = {
                "command_id": "remove_green",
                "preset": dict(preset),
            }
            if hasattr(self.main, "_log"):
                self.main._log(
                    f"[Replay] Recorded SCNR preset "
                    f"(channel={channel}, amount={amount:.2f}, mode={mode}, "
                    f"preserve_lightness={preserve})"
                )
        except Exception:
            # Never let replay bookkeeping kill the dialog
            pass

        # Show applied status (channel name + doc name)
        try:
            ch_label = _tr(_CHANNEL_LABELS.get(str(channel).upper(), str(channel)))
            doc_name = ""
            try:
                if hasattr(self.doc, "display_name"):
                    doc_name = self.doc.display_name() or ""
            except Exception:
                pass
            if doc_name:
                self.status_label.setText(
                    self.tr("✓ Removed {0} from “{1}”").format(ch_label, doc_name)
                )
            else:
                self.status_label.setText(self.tr("✓ Removed {0}").format(ch_label))
        except Exception:
            self.status_label.setText(self.tr("✓ Applied"))

        # Dialog stays open so user can apply to other images; the next
        # Apply resolves its target again.

    def _refresh_document_from_active(self):
        """
        Refresh the dialog's document reference to the currently active document.
        This allows reusing the same dialog on different images.
        """
        try:
            if self.main and hasattr(self.main, "_active_doc"):
                # None (every image closed) clears the stale reference, so
                # Apply offers to open an image instead of editing a closed one.
                self.doc = self.main._active_doc()
        except Exception:
            pass


# ---------- entry points used by main ----------
def open_remove_green_dialog(main, doc=None, preset: dict | None = None):
    """
    Open the Remove Green dialog for a specific document.

    If doc is None, we fall back to main._active_doc for legacy callers.
    """
    from PyQt6.QtWidgets import QMessageBox

    if doc is None:
        doc = getattr(main, "_active_doc", None)
        if callable(doc):
            doc = doc()

    if doc is None or getattr(doc, "image", None) is None:
        from setiastro.saspro.widgets.action_prompt import offer_open_image
        offer_open_image(main, _tr("Remove Green"))
        return

    dlg = RemoveGreenDialog(main, doc, parent=main)

    if preset:
        amt = preset.get("amount", preset.get("strength", preset.get("value", None)))
        if amt is not None:
            dlg.set_amount(float(amt))

        mode = preset.get("mode", preset.get("neutral_mode"))
        if mode is not None:
            dlg.set_mode(str(mode))

        preserve = preset.get("preserve_lightness", preset.get("preserve", True))
        dlg.set_preserve_lightness(bool(preserve))

        channel = preset.get("channel", preset.get("target_channel", "G"))
        dlg.set_channel(str(channel))

    dlg.show()

def apply_remove_green_preset_to_doc(main, doc, preset: dict):
    amt = float(preset.get("amount", preset.get("strength", preset.get("value", 1.0))))
    mode = str(preset.get("mode", preset.get("neutral_mode", "avg"))).lower()
    preserve = bool(preset.get("preserve_lightness", preset.get("preserve", True)))
    channel = str(preset.get("channel", preset.get("target_channel", "G"))).upper()
    remove_green_headless(doc, amount=amt, mode=mode,
                          preserve_lightness=preserve, channel=channel)
    if hasattr(main, "_log"):
        name = doc.display_name() if hasattr(doc, "display_name") else "Image"
        main._log(
            f"SCNR (headless) on '{name}'; channel={channel}, amount={amt:.2f}, "
            f"mode={mode}, preserve_lightness={preserve}"
        )

def open_remove_green_with_preset(main_window, preset: dict | None = None):
    """Double-click a Remove Green shortcut -> open the dialog seeded.
    Subwindow-first doc resolution (harmonized with _open_<tool>_tool)."""
    from PyQt6.QtGui import QIcon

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
        # no image: offer File > Open, then carry on with the preset
        prompt = getattr(main_window, "_prompt_open_image", None)
        if doc is None and callable(prompt) and prompt():
            return open_remove_green_with_preset(main_window, preset)
        return None

    dlg = RemoveGreenDialog(main_window, doc, parent=main_window)
    try:
        from setiastro.saspro.resources import green_path
        dlg.setWindowIcon(QIcon(green_path))
    except Exception:
        pass

    # No on-show reset -> seed directly before show.
    try:
        dlg.seed_from_preset(preset or {})
    except Exception:
        pass

    try:
        main_window._remove_green_dialog = dlg
    except Exception:
        pass

    dlg.show(); dlg.raise_(); dlg.activateWindow()
    return dlg