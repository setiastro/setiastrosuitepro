from __future__ import annotations
from PyQt6.QtWidgets import QDialog, QFormLayout, QDialogButtonBox, QSpinBox, QDoubleSpinBox, QMessageBox
from PyQt6.QtCore import QSettings
from .wavescale_hdr import WaveScaleHDRDialogPro

class WaveScaleHDRPresetDialog(QDialog):
    def __init__(self, parent=None, initial: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("WaveScale HDR — Preset"))
        p = dict(initial or {})
        f = QFormLayout(self)

        self.n_scales = QSpinBox()
        self.n_scales.setRange(2, 10)
        self.n_scales.setValue(int(p.get("n_scales", 5)))

        self.comp = QDoubleSpinBox()
        self.comp.setRange(0.10, 5.00)
        self.comp.setSingleStep(0.05)
        self.comp.setDecimals(2)
        self.comp.setValue(float(p.get("compression_factor", 1.5)))

        self.gamma = QDoubleSpinBox()
        self.gamma.setRange(0.10, 10.00)
        self.gamma.setSingleStep(0.10)
        self.gamma.setDecimals(2)
        self.gamma.setValue(float(p.get("mask_gamma", 5.0)))

        from .wavescale_hdr import clamp_amount
        self.amount = QSpinBox()
        self.amount.setRange(0, 100)
        self.amount.setSuffix(" %")
        self.amount.setValue(int(round(clamp_amount(p.get("amount", 1.0)) * 100)))

        f.addRow(self.tr("Number of Scales:"), self.n_scales)
        f.addRow(self.tr("Coarse Compression:"), self.comp)
        # Dimming: the spin box's lowest step reads "Auto" (stored as 0)
        from .wavescale_hdr_math import clamp_dim_gamma, DIM_MIN, DIM_MAX
        self.dim = QDoubleSpinBox()
        self.dim.setRange(DIM_MIN - 0.05, DIM_MAX)
        self.dim.setSingleStep(0.05)
        self.dim.setDecimals(2)
        self.dim.setSpecialValueText(self.tr("Auto"))
        _dg = clamp_dim_gamma(p.get("dim_gamma", 0.0))
        self.dim.setValue(_dg if _dg > 0.0 else DIM_MIN - 0.05)

        f.addRow(self.tr("Mask Gamma:"), self.gamma)
        f.addRow(self.tr("Dimming:"), self.dim)
        f.addRow(self.tr("Amount:"), self.amount)

        # Same wording as the WaveScale HDR dialog's tooltips.
        tips = (
            (self.n_scales, self.tr(
                "Number of Scales (2-10)\n\n"
                "How many wavelet detail layers the luminance is split into. Each layer holds "
                "detail about twice the size of the one before (1, 2, 4, 8, 16 px...), so 5 "
                "scales reach features about 32 px across and 10 reach about 1000 px. More scales "
                "reach larger structures (broad spiral arms, big nebula gradients) and also apply "
                "a stronger dimming curve at the end.\n\n"
                "Higher -> larger-scale structure enhanced. Default: 5.")),
            (self.comp, self.tr(
                "Coarse Compression (0.10-5.00)\n\n"
                "Strength of the local-contrast boost. It amplifies detail in the "
                "bright regions relative to the broad background, compressing the "
                "overall dynamic range so a bright core reveals structure instead "
                "of clipping to white.\n\n"
                "1.0 = gentle uniform lift; below 1.0 suppresses detail in bright "
                "areas; above ~2.0 can produce halos and a crunchy look. Default: 1.50.")),
            (self.gamma, self.tr(
                "Mask Gamma (0.10-10.00)\n\n"
                "Shapes the luminance mask that steers WHERE the effect is applied "
                "(mask = brightness ^ gamma).\n\n"
                "Higher -> effect concentrated on only the brightest regions, e.g. a "
                "galaxy core. Lower -> effect spreads into fainter areas too, which "
                "also lifts background noise. Default: 5.00.")),
            (self.dim, self.tr(
                "Dimming (Auto, or 1.00-4.00)\n\n"
                "The last step darkens the areas the tool worked on with a power curve "
                "(result ^ dimming). Auto follows Number of Scales (1 + 0.2 x scales: 2.00 "
                "at 5 scales). 1.00 applies no dimming, so the bright areas are not darkened "
                "and only the detail is added; higher darkens them more. Default: Auto.")),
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
            "compression_factor": float(self.comp.value()),
            "mask_gamma": float(self.gamma.value()),
            # the lowest step is "Auto" = 0
            "dim_gamma": (float(self.dim.value()) if self.dim.value() > self.dim.minimum() + 1e-6 else 0.0),
            "amount": float(self.amount.value()) / 100.0,
        }



def run_wavescale_hdr_via_preset(main, preset: dict | None = None, target_doc=None, ctx=None):
    """
    Drive WaveScale HDR headlessly: set dialog controls from 'preset',
    run Preview, then auto-Apply on finish (same pipeline as UI).

    Returns True when applied. From a script (`ctx` given, as
    ctx.run_command does) a failure raises RuntimeError instead.
    """
    p = dict(preset or {})

    # Register as last action for replay (same schema as dialog)
    try:
        payload = {"command_id": "wavescale_hdr", "preset": dict(p)}
        setattr(main, "_last_headless_command", payload)
    except Exception:
        pass

    # Guard flags like other headless tools
    setattr(main, "_wavescale_headless_running", True)
    setattr(main, "_wavescale_guard", True)
    s = QSettings()
    try:
        import time
        s.setValue("wavescale/headless_in_progress", True)
        s.setValue("wavescale/headless_started_at", time.time())
        s.sync()
    except Exception:
        pass

    from setiastro.saspro.headless_utils import normalize_headless_main, unwrap_docproxy

    main, doc, _dm = normalize_headless_main(main, target_doc)
    if doc is None or getattr(doc, "image", None) is None:
        _clear_wavescale_flags(main, s)
        if ctx is not None:
            raise RuntimeError("WaveScale HDR: no image to process.")
        from PyQt6.QtCore import QCoreApplication
        QMessageBox.warning(main or None, "WaveScale HDR", QCoreApplication.translate(
            "WaveScaleHDRPresetDialog",
            "Open an image first (File > Open, or drag a file onto SASpro), "
            "then click its window so it is the active image."))
        return False

    # Build headless dialog and apply preset
    dlg = WaveScaleHDRDialogPro(main, doc, headless=True, bypass_guard=True)
    try:
        dlg.apply_preset(p)
    except Exception:
        pass

    # Start compute (same as pressing Preview), then run the event loop until
    # the dialog finishes: accept() after the apply, reject() on any failure.
    result = 0
    try:
        dlg._start_preview()
        result = dlg.exec()
    finally:
        _clear_wavescale_flags(main, s)
        try:
            dlg.close()          # closeEvent releases the full-size buffers
            dlg.deleteLater()
        except Exception:
            pass
    ok = (result == QDialog.DialogCode.Accepted)
    if not ok and ctx is not None:
        raise RuntimeError("WaveScale HDR did not complete (see the message shown).")
    return ok


def _clear_wavescale_flags(main, settings):
    try:
        settings.setValue("wavescale/headless_in_progress", False); settings.sync()
    except Exception:
        pass
    for name in ("_wavescale_headless_running", "_wavescale_guard"):
        try: delattr(main, name)
        except Exception: setattr(main, name, False)


from setiastro.saspro.tool_cores.wavescale_hdr import apply_wavescale_hdr_to_doc   # noqa: F401,E402  (Qt-free)
