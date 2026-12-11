from __future__ import annotations
import numpy as np
from PyQt6.QtWidgets import QDialog, QFormLayout, QDialogButtonBox, QSpinBox, QDoubleSpinBox, QMessageBox
from .wavescalede import compute_wavescale_dse
from .wavescale_hdr import blend_amount, clamp_amount

# ─────────────────────────────────────────────────────────────────────────────
# Preset editor
# ─────────────────────────────────────────────────────────────────────────────
class WaveScaleDSEPresetDialog(QDialog):
    def __init__(self, parent=None, initial: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("WaveScale Dark Enhancer — Preset"))
        p = dict(initial or {})
        f = QFormLayout(self)

        self.n_scales = QSpinBox()
        self.n_scales.setRange(2, 10)
        self.n_scales.setValue(int(p.get("n_scales", 6)))

        self.boost = QDoubleSpinBox()
        self.boost.setRange(0.10, 10.00)
        self.boost.setDecimals(2)
        self.boost.setSingleStep(0.05)
        self.boost.setValue(float(p.get("boost_factor", 5.0)))

        self.gamma = QDoubleSpinBox()
        self.gamma.setRange(0.10, 10.00)
        self.gamma.setDecimals(2)
        self.gamma.setSingleStep(0.10)
        self.gamma.setValue(float(p.get("mask_gamma", 1.0)))

        self.iters = QSpinBox()
        self.iters.setRange(1, 10)
        self.iters.setValue(int(p.get("iterations", 2)))

        self.amount = QSpinBox()
        self.amount.setRange(0, 100)
        self.amount.setSuffix(" %")
        self.amount.setValue(int(round(clamp_amount(p.get("amount", 1.0)) * 100)))

        f.addRow(self.tr("Number of Scales:"), self.n_scales)
        f.addRow(self.tr("Boost Factor:"), self.boost)
        f.addRow(self.tr("Mask Gamma:"), self.gamma)
        f.addRow(self.tr("Iterations:"), self.iters)
        f.addRow(self.tr("Amount:"), self.amount)

        # Same wording as the WaveScale Dark Enhancer dialog's tooltips.
        tips = (
            (self.n_scales, self.tr(
                "Number of Scales (2-10)\n\n"
                "How many wavelet detail layers the luminance is split into. Each layer holds "
                "detail about twice the size of the one before (1, 2, 4, 8 px...). The finest "
                "layer (about 1 px, mostly noise) is never boosted, so 6 scales work on dark "
                "structure from about 2 to 32 px.\n\n"
                "Higher -> larger dark structures enhanced. Default: 6.")),
            (self.boost, self.tr(
                "Boost Factor (0.10-10.00)\n\n"
                "Strength of the shadow contrast boost: dark detail is pushed darker where "
                "the Dark Mask is white.\n\n"
                "1.0 = no change; below 1.0 softens shadow contrast; 3-5 is the usual range; "
                "above ~7 can look cut out. Default: 5.00.")),
            (self.gamma, self.tr(
                "Mask Gamma (0.10-10.00)\n\n"
                "Shapes the Dark Mask shown in its own window.\n\n"
                "Higher -> only the strongest dark features, such as prominent dust lanes. "
                "Lower -> spreads into subtler shadow texture. Default: 1.00.")),
            (self.iters, self.tr(
                "Iterations (1-10)\n\n"
                "How many times the whole enhancement runs. The mask is rebuilt from the result "
                "each time, so later passes reach detail the first one revealed.\n\n"
                "Higher -> deeper and slower; above 5 rarely helps. Default: 2.")),
            (self.amount, self.tr(
                "Amount (0-100%)\n\n"
                "Blends the finished result with the original image. 100% is the "
                "full effect, 0% leaves the image unchanged.\n\n"
                "Default: 100%.")),
        )
        for w, tip in tips:
            w.setToolTip(tip)
            lab = f.labelForField(w)
            if lab is not None:
                lab.setToolTip(tip)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, parent=self)
        btns.accepted.connect(self.accept); btns.rejected.connect(self.reject)
        f.addRow(btns)

    def result_dict(self) -> dict:
        return {
            "n_scales": int(self.n_scales.value()),
            "boost_factor": float(self.boost.value()),
            "mask_gamma": float(self.gamma.value()),
            "iterations": int(self.iters.value()),
            "amount": float(self.amount.value()) / 100.0,
        }




# The headless runner and the mask reader moved to the Qt-free core module.
from setiastro.saspro.tool_cores.wavescale_dark_enhance import (   # noqa: F401,E402
    run_wavescalede_via_preset, _get_doc_active_mask_2d)
