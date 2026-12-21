# ============================================================
#  ____  _         _____           _ _    _ _
# / ___|| |    __ |_   _|__   ___ | | | _(_) |_
# \___ \| |   / _` || |/ _ \ / _ \| | |/ / | __|
#  ___) | |__| (_| || | (_) | (_) | |   <| | |_
# |____/|_____\__,_||_|\___/ \___/|_|_|\_\_|\__|
#
#  Solar, Lunar, and Planetary Toolkit  (SLaP Toolkit)
#  src/setiastro/saspro/slap_toolkit.py
#
#  Part of Seti Astro Suite Pro
#  Copyright © 2025 Franklin Marek  |  www.setiastro.com
#  All rights reserved.
# ============================================================
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

from PyQt6.QtCore import Qt, QSettings, QTimer, QCoreApplication, QT_TRANSLATE_NOOP
from PyQt6.QtGui import QColor, QIcon
from setiastro.saspro.widgets.factory_reset import make_reset_button
from setiastro.saspro.widgets.theme_colors import PALETTE_EVENTS, mix, restyle, theme_colors
from setiastro.saspro.widgets.action_prompt import Action, ask_action
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QFrame,
)


def _tr(text: str) -> str:
    return QCoreApplication.translate("SLaPToolkit", text)


# ─────────────────────────────────────────────────────────────
# Theme colours: everything neutral comes from the theme's palette, so the
# toolkit reads in Dark, Gray, Light, System and Custom and follows a switch.
# The section accents stay the same in every theme.
# ─────────────────────────────────────────────────────────────

def _rgba(color, alpha: int) -> str:
    """`color` (a QColor or "#rrggbb") at `alpha` 0-255, as a style sheet
    rgba(). Not "#rrggbb" + two more digits: Qt reads eight hex digits as
    #AARRGGBB, which turned every accent tint here into some other colour."""
    q = QColor(color)
    return f"rgba({q.red()},{q.green()},{q.blue()},{int(alpha)})"


def _veil(c, alpha: int) -> str:
    """The theme's text colour at `alpha`: the faint white film these panels
    had on a dark theme, and a faint grey one on a light theme, where the same
    alpha reads weaker, so it is half as strong again there."""
    return _rgba(c.text, alpha if c.dark else round(alpha * 1.5))


def _hint(c) -> QColor:
    """The second line on a tool button: a step quieter than theme soft."""
    return mix(c.text, c.window, 0.4)

# ─────────────────────────────────────────────────────────────
# SLaP modes
# ─────────────────────────────────────────────────────────────

SLAP_MODES = [
    "Solar — Surface",
    "Solar — Surface + Prominence",
    "Solar — Prominence Only",
    "Lunar",
    "Planetary",
]

# The one mask SLaP keeps on an image: opening the toolkit or changing Mode
# replaces it. (Before 2026-12-03 each time added another, named "SLaP — <mode>".)
_SLAP_MASK_ID = "slap_toolkit_mask"

# ─────────────────────────────────────────────────────────────
# Canned workflow definitions (imported into WorkflowAssistant)
# ─────────────────────────────────────────────────────────────

def slap_canned_workflows():
    """
    Returns a list of WorkflowDefinition objects for each SLaP mode.
    Called by WorkflowDialog to populate its canned workflow menu.
    """
    from setiastro.saspro.workflows import WorkflowDefinition, WorkflowStep

    return [
        WorkflowDefinition(
            name="SLaP — Solar Surface",
            description="Full solar surface processing pipeline: crop, pedestal, deconvolution, "
                        "multiscale sharpening, LHE contrast, denoise, colorize.",
            lanes=["main"],
            steps=[
                WorkflowStep(command_id="crop",
                             note="Crop to the solar disc — remove any black border from stacking.",
                             lane="main"),
                WorkflowStep(command_id="pedestal",
                             note="Remove the pedestal / minimum black point.",
                             lane="main"),
                WorkflowStep(command_id="multiscale_decomp",
                             note="Multiscale sharpening: boost layers 1–3, suppress layer 4+ "
                                  "to control noise. Use Linear mode for a clean sharpen.",
                             lane="main"),
                WorkflowStep(command_id="convo",
                             note="Optional: Richardson-Lucy deconvolution with a small PSF radius "
                                  "(1.5–2 px) to restore fine surface detail.",
                             lane="main"),
                WorkflowStep(command_id="clahe",
                             note="CLAHE / LHE to bring out granulation and sunspot structure.",
                             lane="main"),
                WorkflowStep(command_id="cosmicclarity",
                             note="Cosmic Clarity denoise — keep it light, surface detail is precious.",
                             lane="main"),
                WorkflowStep(command_id="curves",
                             note="Inverted-V curves: lift midtones, keep limb darkening natural.",
                             lane="main"),
                WorkflowStep(command_id="mono_to_rgb",
                             note="Colorize: apply a solar palette (warm yellow-orange for white "
                                  "light, red for Hα, violet for Ca-K).",
                             lane="main"),
                WorkflowStep(command_id="save_as",
                             note="Save your result.",
                             lane="main"),
            ],
        ),

        WorkflowDefinition(
            name="SLaP — Solar Surface + Prominence",
            description="Solar processing with prominence enhancement using WaveScale Dark Enhancer "
                        "and a limb mask to protect the disc.",
            lanes=["main"],
            steps=[
                WorkflowStep(command_id="crop",
                             note="Crop to the solar disc, leaving a margin of space around the limb "
                                  "to preserve prominence data.",
                             lane="main"),
                WorkflowStep(command_id="pedestal",
                             note="Remove pedestal.",
                             lane="main"),
                WorkflowStep(command_id="wavescale_dark_enhance",
                             note="WaveScale Dark Enhancer: boost faint prominence signal near the "
                                  "solar limb. Set Mask Gamma high (5–8) so the effect stays outside "
                                  "the bright disc.",
                             lane="main"),
                WorkflowStep(command_id="multiscale_decomp",
                             note="Multiscale: sharpen surface detail on layers 1–3. "
                                  "Leave prominence layers (4–5) with Gain ≤ 1 to avoid boosting noise.",
                             lane="main"),
                WorkflowStep(command_id="clahe",
                             note="LHE / CLAHE on the disc area. Consider masking out space regions.",
                             lane="main"),
                WorkflowStep(command_id="cosmicclarity",
                             note="Light denoise — protect fine prominence filaments.",
                             lane="main"),
                WorkflowStep(command_id="curves",
                             note="S-curve for surface; inverted-V or gentle lift for the limb.",
                             lane="main"),
                WorkflowStep(command_id="mono_to_rgb",
                             note="Colorize with an Hα or white-light solar palette.",
                             lane="main"),
                WorkflowStep(command_id="save_as",
                             note="Save your result.",
                             lane="main"),
            ],
        ),

        WorkflowDefinition(
            name="SLaP — Solar Prominence Only",
            description="Processing for over-exposed prominence-only data where the disc is clipped.",
            lanes=["main"],
            steps=[
                WorkflowStep(command_id="crop",
                             note="Crop to the area of interest around the prominences.",
                             lane="main"),
                WorkflowStep(command_id="pedestal",
                             note="Remove pedestal.",
                             lane="main"),
                WorkflowStep(command_id="wavescale_dark_enhance",
                             note="WaveScale Dark Enhancer: use a low Mask Gamma (1–2) so the "
                                  "effect spreads into faint prominence regions.",
                             lane="main"),
                WorkflowStep(command_id="multiscale_decomp",
                             note="Multiscale: gentle gain on fine layers to reveal prominence "
                                  "structure without amplifying background noise.",
                             lane="main"),
                WorkflowStep(command_id="freqsep",
                             note="Optional Frequency Separation: work on the LF component to "
                                  "improve prominence gradient smoothness.",
                             lane="main"),
                WorkflowStep(command_id="cosmicclarity",
                             note="Denoise the background space aggressively.",
                             lane="main"),
                WorkflowStep(command_id="curves",
                             note="Gentle S-curve — protect the faint tips.",
                             lane="main"),
                WorkflowStep(command_id="mono_to_rgb",
                             note="Colorize: deep red / orange palette for Hα prominences.",
                             lane="main"),
                WorkflowStep(command_id="save_as",
                             note="Save your result.",
                             lane="main"),
            ],
        ),

        WorkflowDefinition(
            name="SLaP — Lunar",
            description="Lunar surface processing: high-contrast terrain detail with controlled "
                        "noise and optional false-color.",
            lanes=["main"],
            steps=[
                WorkflowStep(command_id="crop",
                             note="Crop to the lunar disc.",
                             lane="main"),
                WorkflowStep(command_id="pedestal",
                             note="Remove pedestal.",
                             lane="main"),
                WorkflowStep(command_id="convo",
                             note="Richardson-Lucy deconvolution — PSF 1.5–2.5 px, 20–40 iterations. "
                                  "Bring out crater rims and rilles.",
                             lane="main"),
                WorkflowStep(command_id="multiscale_decomp",
                             note="Multiscale: boost layers 1–4 to enhance fine surface texture. "
                                  "Apply NR on the highest layer to suppress grain.",
                             lane="main"),
                WorkflowStep(command_id="clahe",
                             note="CLAHE to balance the huge dynamic range from bright highlands "
                                  "to dark mare.",
                             lane="main"),
                WorkflowStep(command_id="wavescale_dark_enhance",
                             note="Optional WaveScale: compress the very bright limb regions so "
                                  "terminator detail isn't lost.",
                             lane="main"),
                WorkflowStep(command_id="cosmicclarity",
                             note="Light denoise — preserve crater rim sharpness.",
                             lane="main"),
                WorkflowStep(command_id="curves",
                             note="Contrast S-curve. Lunar images respond well to strong midtone "
                                  "contrast.",
                             lane="main"),
                WorkflowStep(command_id="save_as",
                             note="Save your result.",
                             lane="main"),
            ],
        ),

        WorkflowDefinition(
            name="SLaP — Planetary",
            description="Planetary processing pipeline optimised for small-disc high-magnification "
                        "RGB or narrowband data.",
            lanes=["main", "RGB", "L"],
            steps=[
                WorkflowStep(command_id="crop",
                             note="Crop tightly around the planet to speed up processing.",
                             lane="main",
                             outputs=["cropped"]),
                WorkflowStep(command_id="pedestal",
                             note="Remove pedestal.",
                             lane="main",
                             inputs=["cropped"],
                             outputs=["linear"]),
                WorkflowStep(kind="split",
                             note="Split into RGB colour processing and Luminance sharpening lanes.",
                             lane="main",
                             outputs=["rgb_path", "lum_path"]),

                # ── RGB lane ─────────────────────────────────────────
                WorkflowStep(command_id="white_balance",
                             note="White balance the RGB data before combining with L.",
                             lane="RGB",
                             inputs=["rgb_path"],
                             outputs=["rgb_balanced"]),
                WorkflowStep(command_id="cosmicclarity",
                             note="Light denoise on RGB — keep chroma noise under control.",
                             lane="RGB",
                             inputs=["rgb_balanced"],
                             outputs=["rgb_clean"]),

                # ── Luminance lane ────────────────────────────────────
                WorkflowStep(command_id="convo",
                             note="Richardson-Lucy deconvolution on the luminance channel. "
                                  "PSF 1–2 px, 30–60 iterations. This is where planetary detail lives.",
                             lane="L",
                             inputs=["lum_path"],
                             outputs=["lum_decon"]),
                WorkflowStep(command_id="multiscale_decomp",
                             note="Multiscale sharpening on L: strong gain on layers 1–3, "
                                  "NR on layers 4+. Use Linear mode.",
                             lane="L",
                             inputs=["lum_decon"],
                             outputs=["lum_sharp"]),
                WorkflowStep(command_id="clahe",
                             note="LHE / CLAHE on L to boost belt, zone, and polar cap contrast.",
                             lane="L",
                             inputs=["lum_sharp"],
                             outputs=["lum_final"]),

                # ── Merge ─────────────────────────────────────────────
                WorkflowStep(kind="merge",
                             note="Merge the sharpened L back with the clean RGB.",
                             lane="main",
                             inputs=["rgb_clean", "lum_final"],
                             outputs=["merged"]),
                WorkflowStep(command_id="curves",
                             note="Final contrast and colour curves.",
                             lane="main",
                             inputs=["merged"],
                             outputs=["final"]),
                WorkflowStep(command_id="save_as",
                             note="Save your result.",
                             lane="main",
                             inputs=["final"]),
            ],
        ),
    ]


# ─────────────────────────────────────────────────────────────
# Palette presets
# ─────────────────────────────────────────────────────────────

SLAP_PALETTES = {
    "White Light Solar (warm yellow)": {
        "description": QT_TRANSLATE_NOOP("SLaPToolkit", "Classic warm yellow-orange for white-light solar images."),
        "r": 1.00, "g": 0.85, "b": 0.55,
    },
    "Hα Solar (deep red)": {
        "description": QT_TRANSLATE_NOOP("SLaPToolkit", "Rich red for hydrogen-alpha solar images."),
        "r": 1.00, "g": 0.25, "b": 0.10,
    },
    "Ca-K Solar (violet)": {
        "description": QT_TRANSLATE_NOOP("SLaPToolkit", "Blue-violet for calcium K-line solar images."),
        "r": 0.55, "g": 0.55, "b": 1.00,
    },
    "He I 10830 (teal)": {
        "description": QT_TRANSLATE_NOOP("SLaPToolkit", "Teal-green for helium 10830 Å infrared solar images."),
        "r": 0.30, "g": 0.90, "b": 0.80,
    },
    "Lunar (natural grey)": {
        "description": QT_TRANSLATE_NOOP("SLaPToolkit", "Near-neutral grey with a very slight warm cast — natural lunar look."),
        "r": 1.00, "g": 0.97, "b": 0.90,
    },
    "Lunar (false colour)": {
        "description": QT_TRANSLATE_NOOP("SLaPToolkit", "False-colour blue-grey to bring out mare / highland contrast."),
        "r": 0.75, "g": 0.85, "b": 1.00,
    },
    "Planetary (natural)": {
        "description": QT_TRANSLATE_NOOP("SLaPToolkit", "Neutral — no colour shift, rely on the RGB data."),
        "r": 1.00, "g": 1.00, "b": 1.00,
    },
    "Jupiter (warm)": {
        "description": QT_TRANSLATE_NOOP("SLaPToolkit", "Slightly warm tone to flatter Jupiter's belt colours."),
        "r": 1.00, "g": 0.92, "b": 0.78,
    },
    "Mars (rust)": {
        "description": QT_TRANSLATE_NOOP("SLaPToolkit", "Rust-red palette for Mars."),
        "r": 1.00, "g": 0.60, "b": 0.35,
    },
}

# ─────────────────────────────────────────────────────────────
# Per-mode recommended tool settings
# ─────────────────────────────────────────────────────────────

_MODE_TIPS: Dict[str, Dict[str, str]] = {
    "Solar — Surface": {
        "Deconvolution": QT_TRANSLATE_NOOP("SLaPToolkit", "Richardson-Lucy, PSF 1.5–2 px, 20–30 iterations, no regularization."),
        "Multiscale": QT_TRANSLATE_NOOP("SLaPToolkit", "4 layers, Base σ 1.0. Gain layers 1–3 → 1.3–2.0. Layer 4 → 0.8. NR 0.1–0.2 on layer 4."),
        "LHE / CLAHE": QT_TRANSLATE_NOOP("SLaPToolkit", "Kernel 64–128 px. Contrast limit 2.0–3.0. Brings out granulation beautifully."),
        "WaveScale": QT_TRANSLATE_NOOP("SLaPToolkit", "Not typically needed for surface-only. Use for limb brightening correction."),
        "Colorize": QT_TRANSLATE_NOOP("SLaPToolkit", "White Light: warm yellow.  Hα: deep red.  Ca-K: violet."),
        "Curves": QT_TRANSLATE_NOOP("SLaPToolkit", "Gentle inverted-V: lift midtones, keep shadows and bright limb natural."),
    },
    "Solar — Surface + Prominence": {
        "Deconvolution": QT_TRANSLATE_NOOP("SLaPToolkit", "Richardson-Lucy, PSF 1.5 px, 20 iterations. Apply only to a surface mask."),
        "Multiscale": QT_TRANSLATE_NOOP("SLaPToolkit", "5 layers. Boost layers 1–3 for surface; keep layers 4–5 at Gain 1.0 for prominence."),
        "LHE / CLAHE": QT_TRANSLATE_NOOP("SLaPToolkit", "Use Surface mask to limit contrast boost to the disc only."),
        "WaveScale": QT_TRANSLATE_NOOP("SLaPToolkit", "Key tool here. Mask Gamma 5–8 keeps effect outside the bright disc. "
                     "Compression 1.5–2.0 to lift faint prominences."),
        "Colorize": QT_TRANSLATE_NOOP("SLaPToolkit", "Hα palette. Consider separate colourisation of disc vs. prominence."),
        "Curves": QT_TRANSLATE_NOOP("SLaPToolkit", "Two-zone: S-curve for disc, gentle lift for prominence region."),
    },
    "Solar — Prominence Only": {
        "Deconvolution": QT_TRANSLATE_NOOP("SLaPToolkit", "Not usually needed — prominence data is diffuse. Skip or use very light RL."),
        "Multiscale": QT_TRANSLATE_NOOP("SLaPToolkit", "3–4 layers. Very gentle gain (1.1–1.3) on layers 1–2. Strong NR on layers 3–4."),
        "LHE / CLAHE": QT_TRANSLATE_NOOP("SLaPToolkit", "Small kernel (32–64 px), low contrast limit (1.5). Avoid crushing faint tips."),
        "WaveScale": QT_TRANSLATE_NOOP("SLaPToolkit", "Low Mask Gamma (1–2) to spread the enhancement into faint regions. "
                     "Compression 2.0–3.0."),
        "Colorize": QT_TRANSLATE_NOOP("SLaPToolkit", "Deep red / orange for Hα. Optionally invert for a dramatic black-disc look."),
        "Curves": QT_TRANSLATE_NOOP("SLaPToolkit", "Gentle — protect faint prominence tips from clipping."),
    },
    "Lunar": {
        "Deconvolution": QT_TRANSLATE_NOOP("SLaPToolkit", "Richardson-Lucy is very effective on lunar data. PSF 1.5–3 px, "
                         "20–50 iterations. Use de-ring to suppress ringing at crater rims."),
        "Multiscale": QT_TRANSLATE_NOOP("SLaPToolkit", "5–6 layers. Strong gain (1.5–3.0) on layers 1–4 for fine surface texture. "
                      "Heavy NR (0.3–0.5) on layer 5+."),
        "LHE / CLAHE": QT_TRANSLATE_NOOP("SLaPToolkit", "Large kernel (128–256 px), moderate contrast (2.0–4.0). "
                        "Balances highland/mare dynamic range."),
        "WaveScale": QT_TRANSLATE_NOOP("SLaPToolkit", "Useful for compressing the very bright limb or terminator zone. "
                     "Keep Mask Gamma moderate (3–5)."),
        "Colorize": QT_TRANSLATE_NOOP("SLaPToolkit", "Natural grey or false-colour blue. Colour adds little scientifically "
                    "but can be visually striking."),
        "Curves": QT_TRANSLATE_NOOP("SLaPToolkit", "Strong S-curve — lunar data tolerates aggressive contrast well."),
    },
    "Planetary": {
        "Deconvolution": QT_TRANSLATE_NOOP("SLaPToolkit", "Critical for planetary. PSF 1–2 px, 30–80 iterations. "
                         "RL is best. Deconvolve the L channel before blending with RGB."),
        "Multiscale": QT_TRANSLATE_NOOP("SLaPToolkit", "3–4 layers. Very aggressive gain (2.0–4.0) on layers 1–2, "
                      "Gain ≤ 1 on layers 3–4. NR 0.2–0.4 on upper layers. Use Linear mode."),
        "LHE / CLAHE": QT_TRANSLATE_NOOP("SLaPToolkit", "Small kernel (16–64 px), contrast limit 2.0–3.5. "
                        "Brings out belt detail and polar cap structure."),
        "WaveScale": QT_TRANSLATE_NOOP("SLaPToolkit", "Can help with large-disc targets like Jupiter. "
                     "Compress highlights to prevent the disc from washing out."),
        "Colorize": QT_TRANSLATE_NOOP("SLaPToolkit", "Use the natural RGB data. Fine-tune with white balance, not a palette."),
        "Curves": QT_TRANSLATE_NOOP("SLaPToolkit", "Targeted S-curve: boost midtones strongly, clip highlights carefully."),
    },
}


# ─────────────────────────────────────────────────────────────
# Section card widget
# ─────────────────────────────────────────────────────────────

class _SectionCard(QGroupBox):
    """
    Collapsible section card with colored left accent border and icon.
    accent_color: CSS hex string e.g. "#4a9eff"
    icon: emoji or text glyph shown in the header
    """
    def __init__(self, title: str, parent=None, accent_color: str = "#4a9eff", icon: str = ""):
        super().__init__(parent)
        self.setFlat(True)
        self._accent = accent_color

        # Outer frame provides the colored left border via stylesheet
        self.setObjectName("SLaPCard")

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # ── Header ──
        header = QWidget(self)
        header.setObjectName("SLaPSectionHeader")
        self._header = header
        h_lay = QHBoxLayout(header)
        h_lay.setContentsMargins(8, 5, 8, 5)
        h_lay.setSpacing(6)

        self._toggle = QToolButton(header)
        self._toggle.setArrowType(Qt.ArrowType.DownArrow)
        self._toggle.setCheckable(True)
        self._toggle.setChecked(True)
        self._toggle.setFixedSize(16, 16)
        self._toggle.setToolTip(self.tr("Collapse or expand this section."))

        # Icon label
        if icon:
            icon_lbl = QLabel(icon, header)
            icon_lbl.setStyleSheet("font-size: 14px; background: transparent;")
            icon_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            h_lay.addWidget(self._toggle)
            h_lay.addWidget(icon_lbl)
        else:
            h_lay.addWidget(self._toggle)

        self._title_lbl = QLabel(f"<b>{title}</b>", header)
        h_lay.addWidget(self._title_lbl)
        h_lay.addStretch(1)

        outer.addWidget(header)

        # ── Body ──
        self._body = QWidget(self)
        self._body.setObjectName("SLaPCardBody")
        self._body.setStyleSheet("""
            #SLaPCardBody {
                background: transparent;
            }
        """)
        body_lay = QVBoxLayout(self._body)
        body_lay.setContentsMargins(10, 6, 8, 8)
        body_lay.setSpacing(5)
        self._body_lay = body_lay

        outer.addWidget(self._body)

        self._toggle.toggled.connect(self._on_toggled)
        self._restyle()

    def _restyle(self):
        """Colours from the theme; SLaPToolkitDialog calls this again when it
        changes."""
        c = theme_colors()
        a = self._accent
        restyle(self, f"""
            QGroupBox#SLaPCard {{
                border: none;
                border-left: 3px solid {a};
                margin-top: 0px;
                background: {_veil(c, 6)};
                border-radius: 4px;
            }}
        """)
        restyle(self._header, f"""
            #SLaPSectionHeader {{
                background: qlineargradient(
                    x1:0, y1:0, x2:1, y2:0,
                    stop:0 {_rgba(a, 64)},
                    stop:0.15 {_rgba(a, 24)},
                    stop:1 rgba(0,0,0,0)
                );
                border-radius: 3px;
                padding: 1px 0px;
            }}
        """)
        restyle(self._toggle,
                f"border: none; background: transparent; color: {c.soft.name()};")
        restyle(self._title_lbl,
                f"color: {c.text.name()}; font-size: 12px; background: transparent;")

    def _on_toggled(self, checked: bool):
        self._body.setVisible(checked)
        self._toggle.setArrowType(
            Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow
        )

    def body_layout(self) -> QVBoxLayout:
        return self._body_lay

    def add_widget(self, w: QWidget):
        self._body_lay.addWidget(w)

    def set_collapsed(self, collapsed: bool):
        self._toggle.setChecked(not collapsed)
        self._body.setVisible(not collapsed)


# ─────────────────────────────────────────────────────────────
# Tool launch button
# ─────────────────────────────────────────────────────────────

class _LaunchButton(QPushButton):
    """
    Styled launch button with name + subtitle, hover highlight.
    accent_color: tints the left border and hover background.
    tinted: the whole button is a light wash of the accent (the one-click
    mode mask), not the theme's neutral film.
    """
    def __init__(self, label: str, tip: str, parent=None, accent_color: str = "#4a9eff",
                 tinted: bool = False):
        super().__init__(parent)
        self.setToolTip(tip)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._accent = accent_color
        self._tinted = tinted

        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 6, 8, 6)
        lay.setSpacing(1)

        lbl_name = QLabel(f"<b>{label}</b>", self)
        lbl_name.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

        lbl_tip = QLabel(tip, self)
        lbl_tip.setTextFormat(Qt.TextFormat.RichText)
        lbl_tip.setWordWrap(True)
        lbl_tip.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

        lay.addWidget(lbl_name)
        lay.addWidget(lbl_tip)
        self._lbl_name, self._lbl_tip = lbl_name, lbl_tip
        self._restyle()

    def _restyle(self):
        """Colours from the theme; SLaPToolkitDialog calls this again when it
        changes."""
        c = theme_colors()
        a = self._accent
        if self._tinted:
            sheet = f"""
                QPushButton {{
                    background: {_rgba(a, 15)};
                    border: 1px solid {_rgba(a, 40)};
                    border-left: 2px solid {_rgba(a, 160)};
                    border-radius: 4px;
                    padding: 0px;
                    text-align: left;
                }}
                QPushButton:hover {{
                    background: {_rgba(a, 30)};
                    border: 1px solid {_rgba(a, 80)};
                    border-left: 3px solid {a};
                }}
                QPushButton:pressed {{
                    background: {_rgba(a, 50)};
                }}
            """
        else:
            sheet = f"""
                QPushButton {{
                    background: {_veil(c, 8)};
                    border: 1px solid {_veil(c, 12)};
                    border-left: 2px solid {_rgba(a, 128)};
                    border-radius: 4px;
                    padding: 0px;
                    text-align: left;
                }}
                QPushButton:hover {{
                    background: {_veil(c, 16)};
                    border: 1px solid {_veil(c, 22)};
                    border-left: 2px solid {a};
                }}
                QPushButton:pressed {{
                    background: {_rgba(a, 48)};
                    border-left: 3px solid {a};
                }}
            """
        restyle(self, sheet)
        restyle(self._lbl_name,
                f"color: {c.text.name()}; font-size: 11px; background: transparent;")
        restyle(self._lbl_tip,
                f"color: {_hint(c).name()}; font-size: 9px; background: transparent;")


# ─────────────────────────────────────────────────────────────
# Main SLaP Toolkit Dialog
# ─────────────────────────────────────────────────────────────

class SLaPToolkitDialog(QDialog):
    """
    Solar, Lunar, and Planetary (SLaP) Toolkit

    A floating non-modal panel that groups all planetary/solar/lunar
    processing tools in one place with mode-appropriate tips, palette
    presets, and one-click access to every relevant SASpro tool.
    """

    # The palette preset each mode starts with (mode change and Reset)
    _PALETTE_DEFAULTS = {
        "Solar — Surface":              "White Light Solar (warm yellow)",
        "Solar — Surface + Prominence": "Hα Solar (deep red)",
        "Solar — Prominence Only":      "Hα Solar (deep red)",
        "Lunar":                        "Lunar (natural grey)",
        "Planetary":                    "Planetary (natural)",
    }

    def __init__(self, main, parent=None):
        super().__init__(parent or main)
        self.main = main
        self.settings = getattr(main, "settings", None)

        self.setWindowTitle(self.tr("SLaP Toolkit  —  Solar, Lunar, and Planetary"))
        self.setWindowFlag(Qt.WindowType.Window, True)
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setModal(False)
        try:
            self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        except Exception:
            pass
        self.resize(520, 820)
        self._status_timer = QTimer(self)
        self._status_timer.setSingleShot(True)
        self._status_timer.setInterval(4000)
        self._status_timer.timeout.connect(self._clear_status)
        self._status_sticky = False      # an instruction shown until its step is done
        self._build_ui()
        self._restore_geometry()
        # tips, palette and mask for the restored mode, once
        self._on_mode_changed(self.combo_mode.currentIndex())

    # ─────────────────────────────────────────────────────────
    # UI
    # ─────────────────────────────────────────────────────────

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── Panel header ─────────────────────────────────────
        header_widget = QWidget(self)
        header_widget.setObjectName("SLaPHeader")
        self._header_widget = header_widget
        header_lay = QVBoxLayout(header_widget)
        header_lay.setContentsMargins(12, 10, 12, 10)
        header_lay.setSpacing(4)

        title_row = QHBoxLayout()
        lbl_sun = QLabel("☀️", header_widget)
        lbl_sun.setStyleSheet("font-size: 22px; background: transparent;")
        lbl_title = QLabel("<b>SLaP Toolkit</b>", header_widget)
        lbl_subtitle = QLabel(self.tr("Solar · Lunar · Planetary"), header_widget)
        self._lbl_title, self._lbl_subtitle = lbl_title, lbl_subtitle
        title_row.addWidget(lbl_sun)
        title_row.addSpacing(6)
        title_row.addWidget(lbl_title)
        title_row.addSpacing(8)
        title_row.addWidget(lbl_subtitle)
        title_row.addStretch(1)
        header_lay.addLayout(title_row)

        # Mode row inside header
        mode_row = QHBoxLayout()
        lbl_mode = QLabel(self.tr("Mode:"), header_widget)
        self._lbl_mode = lbl_mode
        self.combo_mode = QComboBox(header_widget)
        self.combo_mode.addItems(SLAP_MODES)
        self.combo_mode.setToolTip(
            self.tr("Select the type of solar-system target you are processing. The tips and palette "
            "preset update to match, and the mode's mask is applied to the active image right away "
            "(Surface + Prominence clears the mask instead).")
        )
        lbl_mode.setToolTip(self.combo_mode.toolTip())
        self.combo_mode.currentIndexChanged.connect(self._on_mode_changed)

        self.btn_open_workflow = QPushButton(self.tr("📋 Workflow"), header_widget)
        self.btn_open_workflow.setToolTip(
            self.tr("Load the matching canned workflow for this mode into the Workflow Assistant.")
        )
        self.btn_open_workflow.clicked.connect(self._open_workflow)

        mode_row.addWidget(lbl_mode)
        mode_row.addWidget(self.combo_mode, 1)
        mode_row.addSpacing(6)
        mode_row.addWidget(self.btn_open_workflow)
        header_lay.addLayout(mode_row)

        root.addWidget(header_widget)

        # ── Mode tip banner ──────────────────────────────────
        self.lbl_mode_tip = QLabel("", self)
        self.lbl_mode_tip.setWordWrap(True)
        root.addWidget(self.lbl_mode_tip)

        # ── Quick actions bar ────────────────────────────────
        qa_widget = QWidget(self)
        # an id selector: a bare sheet here also gave every child its border
        qa_widget.setObjectName("SLaPQuickBar")
        self._qa_widget = qa_widget
        self._qa_buttons = []        # (button, accent)
        qa_lay = QHBoxLayout(qa_widget)
        qa_lay.setContentsMargins(8, 5, 8, 5)
        qa_lay.setSpacing(4)

        def _qa_btn(label: str, tip: str, color: str = "#6a8aaa") -> QPushButton:
            b = QPushButton(label, qa_widget)
            b.setToolTip(tip)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            self._qa_buttons.append((b, color))
            return b

        btn_qa_invert = _qa_btn(self.tr("🔄 Invert Masked Region"),
                                self.tr("Invert the image (Ctrl+I). If a mask is active, only the masked region is inverted."),
                                "#cc8844")
        btn_qa_invert.clicked.connect(lambda: self._trigger("geom_invert"))

        btn_qa_flip = _qa_btn(self.tr("↔ Flip"), self.tr("Flip the image horizontally."), "#6a8aaa")
        btn_qa_flip.clicked.connect(lambda: self._trigger("geom_flip_horizontal"))

        btn_qa_rotate = _qa_btn(self.tr("↺ Rotate"), self.tr("Rotate the image 90° clockwise."), "#6a8aaa")
        btn_qa_rotate.clicked.connect(lambda: self._trigger("geom_rotate_clockwise"))

        btn_qa_resize = _qa_btn(self.tr("⤢ Resize"), self.tr("Resize the image."), "#6a8aaa")
        btn_qa_resize.clicked.connect(lambda: self._trigger("geom_rescale"))

        btn_qa_save = _qa_btn(self.tr("💾 Save As"), self.tr("Save the current image to disk."), "#40a840")
        btn_qa_save.clicked.connect(lambda: self._trigger("save_as"))

        qa_lay.addWidget(btn_qa_invert, 2)
        qa_lay.addWidget(btn_qa_flip, 1)
        qa_lay.addWidget(btn_qa_rotate, 1)
        qa_lay.addWidget(btn_qa_resize, 1)
        qa_lay.addWidget(btn_qa_save, 1)

        root.addWidget(qa_widget)

        # ── Scrollable tool sections ─────────────────────────
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        scroll_widget = QWidget(self)
        # an id selector: a bare "background: transparent" reached every child,
        # the Palette preset box and its drop-down list too
        scroll_widget.setObjectName("SLaPScrollBody")
        scroll_widget.setStyleSheet("QWidget#SLaPScrollBody { background: transparent; }")
        self._scroll_lay = QVBoxLayout(scroll_widget)
        self._scroll_lay.setContentsMargins(8, 8, 8, 4)
        self._scroll_lay.setSpacing(6)
        scroll.setWidget(scroll_widget)
        root.addWidget(scroll, 1)

        # Build all sections
        self._build_sections()
        self._scroll_lay.addStretch(1)

        # ── Bottom bar ───────────────────────────────────────
        bot_widget = QWidget(self)
        # an id selector: a bare sheet here also boxed the status line
        bot_widget.setObjectName("SLaPBottomBar")
        self._bot_widget = bot_widget
        bot = QHBoxLayout(bot_widget)
        bot.setContentsMargins(8, 5, 8, 5)
        self.lbl_status = QLabel(self.tr("Ready."), self)

        btn_close = QPushButton(self.tr("Close"), self)
        btn_close.clicked.connect(self.close)
        self._btn_close = btn_close

        self.btn_reset = make_reset_button(self)
        self.btn_reset.setToolTip(self.tr(
            "Set the palette preset back to this mode's default.\n"
            "The Mode is kept: changing it re-masks the active image."))
        self.btn_reset.clicked.connect(self._reset_to_factory)

        from setiastro.saspro.shortcuts import ShortcutGrip
        bot.addWidget(ShortcutGrip("slap", self))
        bot.addWidget(self.lbl_status, 1)
        bot.addWidget(self.btn_reset)
        bot.addWidget(btn_close)
        root.addWidget(bot_widget)

        self._restyle_all()
        self._theme_ready = True

    # ─────────────────────────────────────────────────────────
    # Theme
    # ─────────────────────────────────────────────────────────

    def changeEvent(self, ev):
        # The window gets the theme switch; the styled children below do not
        # (their own sheets pin their palettes), so restyle them from here.
        if ev.type() in PALETTE_EVENTS and getattr(self, "_theme_ready", False):
            self._restyle_all()
        super().changeEvent(ev)

    def _restyle_all(self):
        """Every colour in the toolkit, from the current theme."""
        c = theme_colors()
        text, soft = c.text.name(), c.soft.name()

        # The banner: navy and gold on a dark theme, its pale twin on a light one
        if c.dark:
            banner = """
                #SLaPHeader {
                    background: qlineargradient(
                        x1:0, y1:0, x2:1, y2:1,
                        stop:0 #1a2a3a,
                        stop:1 #0d1a26
                    );
                    border-bottom: 1px solid #2a4a6a;
                }
            """
            title, subtitle, mode = "#e8d060", "#7aaacc", "#aac"
            combo_bg, combo_bg_hover = "rgba(255,255,255,12)", "rgba(255,255,255,18)"
            combo_text = "#e0e8f0"
            combo_line, combo_line_hover = "rgba(100,160,220,50)", "rgba(100,160,220,120)"
            wf_bg, wf_bg_hover = "rgba(80,140,200,40)", "rgba(80,140,200,80)"
            wf_line, wf_line_hover = "rgba(80,140,200,80)", "rgba(80,140,200,140)"
            wf_text, wf_text_hover = "#9bc", "#cde"
        else:
            blue = QColor("#3a78b0")
            banner = f"""
                #SLaPHeader {{
                    background: qlineargradient(
                        x1:0, y1:0, x2:1, y2:1,
                        stop:0 {mix(c.window, blue, 0.16).name()},
                        stop:1 {mix(c.window, blue, 0.07).name()}
                    );
                    border-bottom: 1px solid {mix(c.window, blue, 0.40).name()};
                }}
            """
            title, subtitle, mode = "#8a6400", "#2f6390", text
            combo_bg, combo_bg_hover = "rgba(255,255,255,170)", "rgba(255,255,255,235)"
            combo_text = text
            combo_line, combo_line_hover = "rgba(58,120,176,110)", "rgba(58,120,176,200)"
            wf_bg, wf_bg_hover = "rgba(58,120,176,30)", "rgba(58,120,176,60)"
            wf_line, wf_line_hover = "rgba(58,120,176,110)", "rgba(58,120,176,170)"
            wf_text, wf_text_hover = "#1f4f7a", "#163a5a"

        restyle(self._header_widget, banner)
        restyle(self._lbl_title, "font-size: 16px; color: %s; letter-spacing: 1px; "
                                 "background: transparent;" % title)
        restyle(self._lbl_subtitle, "font-size: 10px; color: %s; background: transparent;"
                % subtitle)
        restyle(self._lbl_mode, "color: %s; font-size: 11px; background: transparent;" % mode)
        restyle(self.combo_mode, f"""
            QComboBox {{
                background: {combo_bg};
                border: 1px solid {combo_line};
                border-radius: 4px;
                color: {combo_text};
                padding: 3px 8px;
                font-size: 11px;
            }}
            QComboBox:hover {{
                border: 1px solid {combo_line_hover};
                background: {combo_bg_hover};
            }}
            QComboBox::drop-down {{
                border: none;
                width: 20px;
            }}
        """)
        restyle(self.btn_open_workflow, f"""
            QPushButton {{
                background: {wf_bg};
                border: 1px solid {wf_line};
                border-radius: 4px;
                color: {wf_text};
                padding: 3px 10px;
                font-size: 11px;
            }}
            QPushButton:hover {{
                background: {wf_bg_hover};
                color: {wf_text_hover};
                border: 1px solid {wf_line_hover};
            }}
        """)

        restyle(self.lbl_mode_tip,
                "background: rgba(80,140,200,20); "
                "border-bottom: 1px solid rgba(80,140,200,30); "
                f"padding: 5px 12px; font-size: 10px; color: {soft};")

        restyle(self._qa_widget, f"""
            QWidget#SLaPQuickBar {{
                background: rgba(0,0,0,20);
                border-bottom: 1px solid {_veil(c, 8)};
            }}
        """)
        for b, color in self._qa_buttons:
            restyle(b, f"""
                QPushButton {{
                    background: {_veil(c, 8)};
                    border: 1px solid {_veil(c, 12)};
                    border-top: 2px solid {_rgba(color, 128)};
                    border-radius: 4px;
                    color: {soft};
                    padding: 3px 7px;
                    font-size: 10px;
                }}
                QPushButton:hover {{
                    background: {_veil(c, 16)};
                    border-top: 2px solid {color};
                    color: {text};
                }}
                QPushButton:pressed {{
                    background: {_rgba(color, 48)};
                }}
            """)

        for lbl in self._tip_labels:
            restyle(lbl, f"font-size: 10px; color: {soft}; margin: 0 0 4px 0;")
        restyle(self.lbl_palette_desc, f"font-size: 10px; color: {soft};")
        for w in self.findChildren(_SectionCard) + self.findChildren(_LaunchButton):
            w._restyle()

        restyle(self._bot_widget, f"""
            QWidget#SLaPBottomBar {{
                background: rgba(0,0,0,30);
                border-top: 1px solid {_veil(c, 10)};
            }}
        """)
        restyle(self.lbl_status, f"color: {soft}; font-size: 10px;")
        bottom_btn = f"""
            QPushButton {{
                background: {_veil(c, 8)};
                border: 1px solid {_veil(c, 15)};
                border-radius: 4px;
                color: {soft};
                padding: 3px 14px;
                font-size: 11px;
            }}
            QPushButton:hover {{
                background: {_veil(c, 15)};
                color: {text};
            }}
        """
        restyle(self._btn_close, bottom_btn)
        restyle(self.btn_reset, bottom_btn)

    def _tip_label(self) -> QLabel:
        """A section's mode tip; its colour comes from _restyle_all."""
        lbl = QLabel("", self)
        lbl.setWordWrap(True)
        self._tip_labels.append(lbl)
        return lbl

    def _build_sections(self):
        """Build all collapsible tool sections once; tips update on mode change."""
        self._tip_labels = []

        # ── 1. Pre-processing ────────────────────────────────
        sec_pre = _SectionCard(self.tr("1 · Pre-processing"), self, accent_color="#e8a020", icon="✂️")
        self._tip_pre = self._tip_label()
        sec_pre.add_widget(self._tip_pre)

        row_pre = QHBoxLayout()
        btn_crop = _LaunchButton(self.tr("Crop"), self.tr("Remove stacking edges and border artefacts."), accent_color="#e8a020")
        btn_crop.clicked.connect(lambda: self._trigger("crop"))
        btn_pedestal = _LaunchButton(self.tr("Pedestal"), self.tr("Remove the minimum black pedestal value (Ctrl+P)."), accent_color="#e8a020")
        btn_pedestal.clicked.connect(lambda: self._trigger("pedestal"))
        row_pre.addWidget(btn_crop)
        row_pre.addWidget(btn_pedestal)
        sec_pre.body_layout().addLayout(row_pre)

        btn_rgb_align = _LaunchButton(
            self.tr("RGB Align"),
            self.tr("Align R and B channels to G — useful for atmospheric dispersion or "
            "channel misalignment in planetary/solar RGB data."),
            accent_color="#e8a020"
        )
        btn_rgb_align.clicked.connect(lambda: self._trigger("rgb_align"))
        sec_pre.add_widget(btn_rgb_align)

        self._scroll_lay.addWidget(sec_pre)

        # ── 2. Masks ─────────────────────────────────────────
        sec_mask = _SectionCard(self.tr("2 · Masks"), self, accent_color="#cc4444", icon="🎭")
        self._tip_mask = self._tip_label()
        sec_mask.add_widget(self._tip_mask)

        # Mask creation — opens MaskCreationDialog directly on the active doc
        btn_mask = _LaunchButton(
            self.tr("Create Mask"),
            self.tr("Draw freehand, ellipse, or range-selection masks on the active image.")
        )
        btn_mask.clicked.connect(self._do_create_mask)
        sec_mask.add_widget(btn_mask)

        # Disc mask — convenience: full-image ellipse mask pre-sized to the solar/lunar disc
        btn_disc = _LaunchButton(
            self.tr("Quick Disc Mask"),
            self.tr("Open Mask Creation with an ellipse pre-fitted to the image bounds — "
            "ideal for isolating the solar or lunar disc.")
        )
        btn_disc.clicked.connect(self._do_disc_mask)
        sec_mask.add_widget(btn_disc)

        # Auto mask — compute and apply the right mask for the current mode instantly
        self.btn_auto_mask = _LaunchButton(
            self.tr("⚡ Apply SLaP Mode Mask"),
            self.tr("Automatically compute and apply the correct mask for the current mode: "
            "disc mask for Surface, inverted disc for Prominence Only, none for combined."),
            accent_color="#ddaa00", tinted=True
        )
        self.btn_auto_mask.clicked.connect(self._apply_slap_mask)
        sec_mask.add_widget(self.btn_auto_mask)

        # Invert / remove mask shortcuts
        row_mask_ops = QHBoxLayout()
        btn_invert = _LaunchButton(self.tr("Invert Mask"), self.tr("Invert the currently active mask (Ctrl+Shift+I)."), accent_color="#cc4444")
        btn_invert.clicked.connect(lambda: self._trigger("invert_mask"))
        btn_show = _LaunchButton(self.tr("Show Mask"), self.tr("Toggle mask overlay on the active image."), accent_color="#cc4444")
        btn_show.clicked.connect(self._do_toggle_mask_overlay)
        btn_remove = _LaunchButton(self.tr("Remove Mask"), self.tr("Remove the active mask from the document."), accent_color="#cc4444")
        btn_remove.clicked.connect(lambda: self._trigger("remove_mask"))
        row_mask_ops.addWidget(btn_invert)
        row_mask_ops.addWidget(btn_show)
        row_mask_ops.addWidget(btn_remove)
        sec_mask.body_layout().addLayout(row_mask_ops)

        self._scroll_lay.addWidget(sec_mask)

        # ── 3. Deconvolution ─────────────────────────────────
        sec_decon = _SectionCard(self.tr("3 · Deconvolution"), self, accent_color="#9060e0", icon="🔬")
        self._tip_decon = self._tip_label()
        sec_decon.add_widget(self._tip_decon)

        btn_decon = _LaunchButton(
            self.tr("Convolution / Deconvolution"),
            self.tr("Richardson-Lucy deconvolution to restore diffraction-limited detail.")
        )
        btn_decon.clicked.connect(lambda: self._trigger("convo"))
        sec_decon.add_widget(btn_decon)

        self._scroll_lay.addWidget(sec_decon)

        # ── 4. Multiscale Sharpening ─────────────────────────
        sec_ms = _SectionCard(self.tr("4 · Multiscale Sharpening"), self, accent_color="#2080e0", icon="🔷")
        self._tip_ms = self._tip_label()
        sec_ms.add_widget(self._tip_ms)

        btn_ms = _LaunchButton(
            self.tr("Multiscale Decomposition"),
            self.tr("Per-layer gain, threshold, and NR — the most powerful sharpening tool in SASpro.")
        )
        btn_ms.clicked.connect(lambda: self._trigger("multiscale_decomp"))
        sec_ms.add_widget(btn_ms)

        self._scroll_lay.addWidget(sec_ms)

        # ── 5. Contrast Enhancement ──────────────────────────
        sec_ce = _SectionCard(self.tr("5 · Contrast Enhancement"), self, accent_color="#20a060", icon="📊")
        self._tip_ce = self._tip_label()
        sec_ce.add_widget(self._tip_ce)

        row_ce = QHBoxLayout()
        btn_clahe = _LaunchButton("CLAHE / LHE", self.tr("Local histogram equalisation — essential for solar and lunar."), accent_color="#20a060")
        btn_clahe.clicked.connect(lambda: self._trigger("clahe"))
        btn_wavescale = _LaunchButton(self.tr("WaveScale Dark Enhancer"), self.tr("Wavelet-based local contrast + prominence boost."), accent_color="#20a060")
        btn_wavescale.clicked.connect(lambda: self._trigger("wavescale_dark_enhance"))
        row_ce.addWidget(btn_clahe)
        row_ce.addWidget(btn_wavescale)
        sec_ce.body_layout().addLayout(row_ce)

        btn_freqsep = _LaunchButton(
            self.tr("Frequency Separation"),
            self.tr("Split LF/HF for targeted processing of large-scale gradients and fine detail separately.")
        )
        btn_freqsep.clicked.connect(lambda: self._trigger("freqsep"))
        sec_ce.add_widget(btn_freqsep)

        self._scroll_lay.addWidget(sec_ce)

        # ── 6. Noise Reduction ───────────────────────────────
        sec_nr = _SectionCard(self.tr("6 · Noise Reduction"), self, accent_color="#20a0a0", icon="🔇")
        self._tip_nr = self._tip_label()
        sec_nr.add_widget(self._tip_nr)

        btn_cc = _LaunchButton(
            "Cosmic Clarity",
            self.tr("AI-powered denoise and sharpen — use denoise mode for solar/planetary noise reduction.")
        )
        btn_cc.clicked.connect(lambda: self._trigger("cosmicclarity"))
        sec_nr.add_widget(btn_cc)

        self._scroll_lay.addWidget(sec_nr)

        # ── 7. Colorization ──────────────────────────────────
        sec_col = _SectionCard(self.tr("7 · Colorization"), self, accent_color="#e04080", icon="🎨")
        self._tip_col = self._tip_label()
        sec_col.add_widget(self._tip_col)

        # Palette picker
        pal_row = QHBoxLayout()
        pal_tip = self.tr("Color that Mono to RGB / Colorize gives the image. Each mode picks a "
                          "default; the note below describes the selected one.")
        lbl_palette = QLabel(self.tr("Palette preset:"))
        lbl_palette.setToolTip(pal_tip)
        pal_row.addWidget(lbl_palette)
        self.combo_palette = QComboBox(self)
        self.combo_palette.setToolTip(pal_tip)
        self.combo_palette.addItems(list(SLAP_PALETTES.keys()))
        self.combo_palette.currentTextChanged.connect(self._on_palette_changed)
        pal_row.addWidget(self.combo_palette, 1)
        sec_col.body_layout().addLayout(pal_row)

        self.lbl_palette_desc = QLabel("", self)
        self.lbl_palette_desc.setWordWrap(True)
        sec_col.add_widget(self.lbl_palette_desc)

        btn_mono_rgb = _LaunchButton(
            self.tr("Mono to RGB / Colorize"),
            self.tr("Convert mono image to RGB, then apply curves to colorize with the selected palette.")
        )
        btn_mono_rgb.clicked.connect(self._do_mono_to_rgb)
        sec_col.add_widget(btn_mono_rgb)

        self._scroll_lay.addWidget(sec_col)

        # ── 8. Tone and Colour ─────────────────────────────────
        sec_tone = _SectionCard(self.tr("8 · Tone and Colour"), self, accent_color="#e07020", icon="🌗")
        self._tip_tone = self._tip_label()
        sec_tone.add_widget(self._tip_tone)
        btn_curves = _LaunchButton(
            self.tr("Curves"),
            self.tr("S-curve for contrast, inverted-V for solar midtone lift. "
            "Works identically to Photoshop curves.")
        )
        btn_curves.clicked.connect(lambda: self._trigger("curves"))
        sec_tone.add_widget(btn_curves)
        btn_satchroma = _LaunchButton(
            self.tr("Saturation / Chroma"),
            self.tr("Hue-selective saturation (HSV) or chroma (Lab) adjustment via a "
            "draggable curve over the hue wheel.")
        )
        btn_satchroma.clicked.connect(lambda: self._trigger("satchroma"))
        sec_tone.add_widget(btn_satchroma)
        btn_wb = _LaunchButton(self.tr("White Balance"), self.tr("Balance RGB channels before or after palette application."), accent_color="#e07020")
        btn_wb.clicked.connect(lambda: self._trigger("white_balance"))
        sec_tone.add_widget(btn_wb)
        btn_sellum = _LaunchButton(
            self.tr("Selective Luminance"),
            self.tr("Apply colour/contrast adjustments only to a specific luminance band — "
            "ideal for taming clipped solar disc vs. dark space.")
        )
        btn_sellum.clicked.connect(lambda: self._trigger("selective_lum"))
        sec_tone.add_widget(btn_sellum)

        btn_fx = _LaunchButton(
            "FX",
            self.tr("Orton glow, soft focus, bloom, vignette, grain, split tone — "
            "pick an effect from the dropdown.")
        )
        btn_fx.clicked.connect(lambda: self._trigger("fx"))
        sec_tone.add_widget(btn_fx)

        self._scroll_lay.addWidget(sec_tone)

        # ── 9. Output ────────────────────────────────────────
        sec_out = _SectionCard(self.tr("9 · Output"), self, accent_color="#40a840", icon="💾")
        btn_save = _LaunchButton(self.tr("Save As"), self.tr("Save the processed result to disk."), accent_color="#40a840")
        btn_save.clicked.connect(lambda: self._trigger("save_as"))
        sec_out.add_widget(btn_save)
        self._scroll_lay.addWidget(sec_out)



        # Store section refs for show/hide logic
        self._sec_decon = sec_decon

    # ─────────────────────────────────────────────────────────
    # Inline tool handlers
    # ─────────────────────────────────────────────────────────

    def _active_doc(self):
        """Mirror of main_window._active_doc() — get the current document."""
        try:
            if hasattr(self.main, "_active_doc"):
                return self.main._active_doc()
            if hasattr(self.main, "mdi") and self.main.mdi.activeSubWindow():
                sw = self.main.mdi.activeSubWindow().widget()
                doc = getattr(sw, "document", None)
                if doc is not None:
                    return doc
            if getattr(self.main, "docman", None) and self.main.docman._docs:
                return self.main.docman._docs[-1]
        except Exception:
            pass
        return None

    def _offer_open_image(self, retry):
        """No image to work on: offer File > Open, then run `retry` (the step
        the user clicked) on the image they open."""
        choice = ask_action(self, "SLaP Toolkit", self.tr(
            "No image is open. This step works on the active image."), [
            Action("open", self.tr("Open Image…"), "recommended", self.tr(
                "Opens File > Open, then runs this step on the image you open."))],
            icon="info")
        if choice != "open":
            return
        act = getattr(self.main, "act_open", None)
        if act is None:
            return
        act.trigger()
        doc = self._active_doc()
        if doc is not None and getattr(doc, "image", None) is not None:
            retry()

    def _do_mono_to_rgb(self):
        """
        1. Convert the active mono image to RGB (duplicate channel).
        2. Immediately apply headless curves to colorize using the selected
           SLaP palette — no dialog, no tip box, just done.

        Palette RGB values are treated as per-channel midpoint multipliers:
          r=1.0, g=0.85, b=0.55  →  midpoint curve that pushes each channel's
          output to those relative levels, giving a warm yellow cast.
        """
        import numpy as np

        doc = self._active_doc()
        if doc is None or getattr(doc, "image", None) is None:
            self._offer_open_image(self._do_mono_to_rgb)
            return

        # ── Step 1: mono → RGB ───────────────────────────────────────────
        from setiastro.saspro.workflows import _find_action_by_command_id
        act = _find_action_by_command_id(self.main, "mono_to_rgb")
        if act is None:
            QMessageBox.warning(
                self, "SLaP Toolkit",
                self.tr("Could not find 'Convert Mono to RGB' action.\n"
                "Make sure act_mono_to_rgb is registered with command_id 'mono_to_rgb'.")
            )
            return
        try:
            act.trigger()
        except Exception as e:
            QMessageBox.critical(self, "SLaP Toolkit", self.tr("Mono to RGB failed:\n{0}").format(e))
            return

        # ── Step 2: re-fetch doc after the mono→RGB edit ─────────────────
        doc = self._active_doc()
        if doc is None or getattr(doc, "image", None) is None:
            self._status(self.tr("Converted to RGB."))
            return

        # ── Step 3: build per-channel LUTs from palette RGB weights ───────
        pal_name = self.combo_palette.currentText()
        pal = SLAP_PALETTES.get(pal_name, {})
        r_w = float(pal.get("r", 1.0))
        g_w = float(pal.get("g", 1.0))
        b_w = float(pal.get("b", 1.0))

        # All weights == 1.0 → Planetary/natural — skip curves entirely
        if abs(r_w - 1.0) < 0.01 and abs(g_w - 1.0) < 0.01 and abs(b_w - 1.0) < 0.01:
            self._status(self.tr("Converted to RGB — palette: {0} (neutral, no colour shift).").format(pal_name))
            return

        def _weight_to_lut(w: float, size: int = 65536) -> np.ndarray:
            """
            Build a monotone LUT that maps [0..1] → [0..1] with a midpoint
            at (0.5, 0.5*w), shaped by a PCHIP spline through:
              (0, 0) → (0.5, 0.5*w) → (1.0, min(1, w))
            This gives a smooth curve that honours the palette weight as a
            midtone multiplier without hard clipping.
            """
            pts_x = np.array([0.0,      0.5,        1.0],            dtype=np.float64)
            pts_y = np.array([0.0, 0.5 * w, min(1.0, w)],            dtype=np.float64)
            # ensure monotone y (no inversions for w < 1)
            pts_y = np.clip(pts_y, 0.0, 1.0)
            inp = np.linspace(0.0, 1.0, size, dtype=np.float64)
            try:
                from scipy.interpolate import PchipInterpolator
                f = PchipInterpolator(pts_x, pts_y, extrapolate=False)
                out = np.clip(f(inp), 0.0, 1.0)
            except ImportError:
                out = np.interp(inp, pts_x, pts_y)
            return out.astype(np.float32)

        lut_r = _weight_to_lut(r_w)
        lut_g = _weight_to_lut(g_w)
        lut_b = _weight_to_lut(b_w)

        # ── Step 4: apply headlessly ──────────────────────────────────────
        try:
            img = np.asarray(doc.image, dtype=np.float32)
            if img.ndim != 3 or img.shape[2] < 3:
                self._status(self.tr("Converted to RGB — image isn't 3-channel yet, skipping palette."))
                return

            out = img.copy()
            size = len(lut_r)
            def _apply(ch, lut):
                idx = np.clip((ch * (size - 1)).astype(np.int32), 0, size - 1)
                return lut[idx]

            out[:, :, 0] = _apply(img[:, :, 0], lut_r)
            out[:, :, 1] = _apply(img[:, :, 1], lut_g)
            out[:, :, 2] = _apply(img[:, :, 2], lut_b)
            out = np.clip(out, 0.0, 1.0).astype(np.float32)

            # Respect active mask if present
            mid = getattr(doc, "active_mask_id", None)
            if mid:
                masks = getattr(doc, "masks", {}) or {}
                layer = masks.get(mid)
                m = np.asarray(getattr(layer, "data", None)) if layer else None
                if m is not None and m.size > 0:
                    m = np.clip(m.astype(np.float32), 0.0, 1.0)
                    if m.ndim == 2:
                        m = m[:, :, None]
                    out = m * out + (1.0 - m) * img

            meta = {
                "step_name": f"SLaP Colorize ({pal_name})",
                "palette": pal_name,
                "weights": {"r": r_w, "g": g_w, "b": b_w},
                "masked": bool(mid),
                "mask_id": mid,
            }
            doc.apply_edit(out, metadata=meta, step_name=f"SLaP Colorize ({pal_name})")

            # Refresh view
            try:
                if hasattr(self.main, "_active_view"):
                    vw = self.main._active_view()
                    if vw and hasattr(vw, "_render"):
                        vw._render(rebuild=True)
            except Exception:
                pass

            self._status(self.tr("Colorized: {0}  (R={1:.2f}  G={2:.2f}  B={3:.2f})").format(pal_name, r_w, g_w, b_w))

        except Exception as e:
            QMessageBox.critical(self, "SLaP Toolkit", self.tr("Palette colorize failed:\n{0}").format(e))

    def _do_create_mask(self):
        """Open MaskCreationDialog on the active document."""
        doc = self._active_doc()
        if doc is None or getattr(doc, "image", None) is None:
            self._offer_open_image(self._do_create_mask)
            return
        try:
            from setiastro.saspro.mask_creation import MaskCreationDialog
            dlg = MaskCreationDialog(doc.image, parent=self.main, auto_push_on_ok=True)
            dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
            dlg.show()
            self._status(self.tr("Mask creation opened."))
        except Exception as e:
            QMessageBox.critical(self, "SLaP Toolkit", self.tr("Could not open Mask Creation:\n{0}").format(e))

    def _do_disc_mask(self):
        """
        Open MaskCreationDialog with an ellipse pre-fitted to the full image bounds.
        Perfect starting point for a solar or lunar disc mask — the user can then
        resize and reposition the ellipse to match the actual disc.
        """
        doc = self._active_doc()
        if doc is None or getattr(doc, "image", None) is None:
            self._offer_open_image(self._do_disc_mask)
            return
        try:
            from setiastro.saspro.mask_creation import MaskCreationDialog
            from PyQt6.QtCore import QRectF, QTimer as _QTimer

            dlg = MaskCreationDialog(doc.image, parent=self.main, auto_push_on_ok=True)
            dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)

            def _pre_fit_ellipse():
                """
                After the canvas is visible, switch to Ellipse mode and add an
                ellipse covering ~90 % of the image — a good starting disc mask.
                """
                try:
                    from PyQt6.QtCore import QRectF, QPointF
                    from setiastro.saspro.mask_creation import InteractiveEllipseItem
                    from PyQt6.QtGui import QBrush
                    from PyQt6.QtCore import Qt as _Qt

                    canvas = dlg.canvas
                    canvas.set_mode("ellipse")
                    dlg.ellipse_btn.setChecked(True)

                    h, w = doc.image.shape[:2]
                    margin_x = w * 0.05
                    margin_y = h * 0.05
                    rect = QRectF(margin_x, margin_y,
                                  w - 2 * margin_x, h - 2 * margin_y)

                    ell = InteractiveEllipseItem(
                        QRectF(0, 0, rect.width(), rect.height())
                    )
                    ell.setBrush(QBrush(_Qt.BrushStyle.NoBrush))
                    ell.setZValue(1)
                    ell.setPos(rect.topLeft())
                    canvas.scene.addItem(ell)
                    canvas.shapes.append(ell)
                    canvas.fit_to_view()
                    dlg._invalidate_base_mask()
                except Exception:
                    pass  # non-fatal — user can draw manually

            dlg.show()
            _QTimer.singleShot(150, _pre_fit_ellipse)
            # The instruction stays until Mask Creation closes (a bound method:
            # Qt drops the connection if this dialog closes first).
            dlg.finished.connect(self._on_disc_mask_finished)
            self._status(self.tr("Disc mask opened. In Mask Creation, drag the green ellipse to move it "
                                 "and its edge handles to resize it to your disc, then click OK."),
                         sticky=True)
        except Exception as e:
            QMessageBox.critical(self, "SLaP Toolkit", self.tr("Could not open Disc Mask:\n{0}").format(e))

    def _on_disc_mask_finished(self, result: int):
        """Mask Creation closed: the disc-mask instruction is done with,
        unless a newer message has replaced it already."""
        if not getattr(self, "_status_sticky", False):
            return
        if int(result) == int(QDialog.DialogCode.Accepted.value):
            self._status(self.tr("Disc mask created."))
        else:
            self._status_sticky = False
            self._clear_status()

    # ─────────────────────────────────────────────────────────
    # SLaP auto-mask
    # ─────────────────────────────────────────────────────────

    def _apply_slap_mask(self):
        """
        Compute and apply the appropriate mask for the current SLaP mode
        directly to the active document — no dialog required.

        Mode → mask strategy:
          Solar — Surface          : range selection brightness ≥ 0.20
                                     (captures the bright disc, excludes dark space)
          Solar — Surface+Prominence: no mask (clear any existing)
          Solar — Prominence Only  : build disc mask (brightness ≥ 0.20), feather,
                                     then INVERT → selects the dim prominence region
          Lunar                    : range selection brightness ≥ 0.15
                                     (disc isolation — moon is always bright)
          Planetary                : range selection brightness ≥ 0.10
                                     (tight disc, very dark background)
        """
        import numpy as np

        doc = self._active_doc()
        if doc is None or getattr(doc, "image", None) is None:
            self._offer_open_image(self._apply_slap_mask)
            return

        mode = self.combo_mode.currentText()

        # ── Surface+Prominence: clear mask so all tools see the full image ──
        # Only SLaP's own mask: a mask the user made stays (Remove Mask clears it).
        if mode == "Solar — Surface + Prominence":
            try:
                if self._drop_slap_masks(doc):
                    if hasattr(doc, "changed"):
                        doc.changed.emit()
                try:
                    if hasattr(self.main, "_refresh_mask_action_states"):
                        self.main._refresh_mask_action_states()
                except Exception:
                    pass
                if getattr(doc, "active_mask_id", None):
                    self._status(self.tr("Surface + Prominence needs no mask. The mask you made "
                                         "is still active: Remove Mask clears it."))
                else:
                    self._status(self.tr("Mask cleared — full image active for Surface + Prominence."))
            except Exception as e:
                self._status(self.tr("Could not clear mask: {0}").format(e))
            return

        # ── All other modes: compute a luminance range mask ──────────────────
        img = np.asarray(doc.image, dtype=np.float32)

        # Collapse to luminance
        if img.ndim == 3 and img.shape[2] >= 3:
            L = 0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2]
        elif img.ndim == 3 and img.shape[2] == 1:
            L = img[:, :, 0]
        else:
            L = img

        L = np.clip(L, 0.0, 1.0).astype(np.float32)

        # Per-mode: build the DISC mask (brightness >= threshold), then
        # invert it for prominence modes so we select the dark region.
        # For surface modes we use the disc mask directly.
        mode_params = {
            # mode:                     (disc_threshold, feather_px)
            "Solar — Surface":          (0.20, 5),
            "Solar — Prominence Only":  (0.20, 5),   # same disc threshold, then inverted
            "Lunar":                    (0.15, 8),
            "Planetary":                (0.10, 3),
        }
        disc_threshold, feather_px = mode_params.get(mode, (0.20, 5))

        # Step 1: build disc mask — bright pixels (the solar/lunar disc)
        mask = np.where(L >= disc_threshold, 1.0, 0.0).astype(np.float32)

        # Step 2: feather BEFORE inverting so the edge transition is correct
        if feather_px > 0:
            try:
                import cv2
                mask = cv2.GaussianBlur(mask, (0, 0), float(feather_px))
            except ImportError:
                k = max(1, feather_px * 2 + 1)
                w = np.ones((k,), dtype=np.float32) / float(k)
                mask = np.apply_along_axis(lambda r: np.convolve(r, w, mode='same'), 1, mask)
                mask = np.apply_along_axis(lambda c: np.convolve(c, w, mode='same'), 0, mask)

        mask = np.clip(mask, 0.0, 1.0).astype(np.float32)

        # Step 3: invert for prominence — we want the dim region outside the disc
        invert = (mode == "Solar — Prominence Only")
        if invert:
            mask = 1.0 - mask

        # Attach mask to document using MaskLayer. One SLaP mask per image:
        # the fixed id replaces the last one instead of stacking another.
        try:
            from setiastro.saspro.masks_core import MaskLayer

            self._drop_slap_masks(doc)
            layer = MaskLayer(
                id=_SLAP_MASK_ID,
                name=f"SLaP — {mode}",
                data=mask,
                invert=False,
                opacity=1.0,
                mode="affect",
                visible=True,
            )
            doc.add_mask(layer, make_active=True)
            # Ensure active_mask_id is set — some add_mask implementations
            # don't set this automatically when make_active=True
            if getattr(doc, "active_mask_id", None) != layer.id:
                doc.active_mask_id = layer.id
            if hasattr(doc, "changed"):
                doc.changed.emit()
            # Also call the main window's mask state refresh so toolbar/menu
            # buttons (Remove Mask, Show Mask etc.) reflect the new mask
            try:
                mw = self.main
                if hasattr(mw, "_refresh_mask_action_states"):
                    mw._refresh_mask_action_states()
            except Exception:
                pass

            if invert:
                direction = self.tr("disc ≥ {0:.2f} then inverted → prominence region").format(disc_threshold)
            else:
                direction = self.tr("brightness ≥ {0:.2f}").format(disc_threshold)
            self._status(
                self.tr("Mask applied: {0} ({1}, feather {2}px). Adjust with Mask Tools if needed.").format(mode, direction, feather_px)
            )

            # Refresh the active view overlay
            try:
                if hasattr(self.main, "_active_view"):
                    vw = self.main._active_view()
                    if vw and hasattr(vw, "_render"):
                        vw._render(rebuild=True)
            except Exception:
                pass

        except Exception as e:
            QMessageBox.critical(
                self, "SLaP Toolkit",
                self.tr("Could not attach mask to document:\n\n{0}").format(e)
            )

    @staticmethod
    def _drop_slap_masks(doc) -> bool:
        """Remove SLaP's own mask from ``doc``, and the copies older versions
        stacked under random ids (layers named "SLaP — ..."). Other masks stay.
        True if anything was removed."""
        masks = getattr(doc, "masks", None)
        if not isinstance(masks, dict) or not hasattr(doc, "remove_mask"):
            return False
        ids = [mid for mid, layer in list(masks.items())
               if mid == _SLAP_MASK_ID
               or str(getattr(layer, "name", "") or "").startswith("SLaP — ")]
        for mid in ids:
            doc.remove_mask(mid)
        return bool(ids)

    def _do_toggle_mask_overlay(self):
        """Toggle the mask overlay on the active ImageSubWindow view."""
        try:
            if hasattr(self.main, "_active_view"):
                vw = self.main._active_view()
            elif hasattr(self.main, "mdi") and self.main.mdi.activeSubWindow():
                sw = self.main.mdi.activeSubWindow()
                vw = sw.widget() if sw else None
            else:
                vw = None

            if vw is None:
                self._status(self.tr("No active view."))
                return

            if not hasattr(vw, "toggle_mask_overlay"):
                self._status(self.tr("Active view does not support mask overlay."))
                return

            vw.toggle_mask_overlay()
            if getattr(vw, "show_mask_overlay", False):
                self._status(self.tr("Mask overlay ON."))
            else:
                self._status(self.tr("Mask overlay OFF."))
        except Exception as e:
            self._status(self.tr("Mask overlay error: {0}").format(e))

    # ─────────────────────────────────────────────────────────
    # Mode logic
    # ─────────────────────────────────────────────────────────

    def _on_mode_changed(self, idx: int):
        mode = SLAP_MODES[idx]
        tips = _MODE_TIPS.get(mode, {})

        # Banner
        mode_summaries = {
            "Solar — Surface":
                self.tr("Surface-only solar processing. Optimised for granulation, sunspots, "
                "and active region detail. Deconvolution and multiscale are the key tools."),
            "Solar — Surface + Prominence":
                self.tr("Full-disc solar with prominence enhancement. WaveScale Dark Enhancer "
                "lifts faint filament structure outside the solar limb."),
            "Solar — Prominence Only":
                self.tr("Over-exposed prominence data where the disc is clipped. "
                "Emphasis on gentle enhancement of faint extremities without noise amplification."),
            "Lunar":
                self.tr("High-contrast lunar surface detail. Richardson-Lucy deconvolution and "
                "strong multiscale sharpening are the workhorses here."),
            "Planetary":
                self.tr("Small-disc high-magnification planetary data. L+RGB split workflow — "
                "deconvolve and sharpen L hard, denoise RGB gently, then blend."),
        }
        self.lbl_mode_tip.setText(mode_summaries.get(mode, ""))

        # Per-section tips
        self._tip_pre.setText(
            self.tr("Crop first to remove stacking edge artefacts. "
            "Then remove the pedestal to set a clean black point.")
        )
        self._tip_decon.setText(_tr(tips.get("Deconvolution", "")))
        self._tip_ms.setText(_tr(tips.get("Multiscale", "")))
        self._tip_ce.setText(_tr(tips.get("LHE / CLAHE", "")) + "\n" + _tr(tips.get("WaveScale", "")))
        self._tip_nr.setText(_tr(tips.get("Cosmicclarity",
            QT_TRANSLATE_NOOP("SLaPToolkit", "Cosmic Clarity denoise — keep it light to preserve fine detail."))))
        self._tip_tone.setText(_tr(tips.get("Curves", "")))
        self._tip_col.setText(_tr(tips.get("Colorize", "")))
        self._tip_mask.setText(
            self.tr("Use masks to constrain tools to specific image zones — "
            "disc vs. limb vs. space — especially important for prominence work.")
        )

        # Auto-select a sensible palette default for the mode
        default_pal = self._PALETTE_DEFAULTS.get(mode)
        if default_pal and default_pal in SLAP_PALETTES:
            self.combo_palette.blockSignals(True)
            self.combo_palette.setCurrentText(default_pal)
            self.combo_palette.blockSignals(False)
            self._on_palette_changed(default_pal)

        # Deconvolution is less relevant for prominence-only — keep visible
        # but flag in the tip that it's optional (already done via tip text above)

        # Update the auto-mask button label to show what will happen for this mode
        auto_mask_labels = {
            "Solar — Surface":
                self.tr("⚡ Apply Disc Mask  (brightness ≥ 0.20)"),
            "Solar — Surface + Prominence":
                self.tr("⚡ Clear Mask  (full image — no mask needed)"),
            "Solar — Prominence Only":
                self.tr("⚡ Apply Prominence Mask  (disc ≥ 0.20, then inverted)"),
            "Lunar":
                self.tr("⚡ Apply Disc Mask  (brightness ≥ 0.15)"),
            "Planetary":
                self.tr("⚡ Apply Disc Mask  (brightness ≥ 0.10)"),
        }
        if hasattr(self, "btn_auto_mask"):
            # Update the bold label inside the _LaunchButton
            try:
                lbl = self.btn_auto_mask.findChildren(QLabel)[0]
                lbl.setText(f"<b>{auto_mask_labels.get(mode, self.tr('⚡ Apply SLaP Mode Mask'))}</b>")
            except Exception:
                pass

        self._save_mode()

        # Auto-apply the right mask for this mode if a document is already open.
        # Runs silently — no dialog, no confirmation. If no doc is open yet,
        # _apply_slap_mask() will return cleanly without an error.
        if self._active_doc() is not None:
            self._apply_slap_mask()

    def _on_palette_changed(self, name: str):
        pal = SLAP_PALETTES.get(name, {})
        self.lbl_palette_desc.setText(_tr(pal.get("description", "")))

    def _reset_to_factory(self):
        """Reset: the palette preset back to the current mode's default. The
        Mode (target type) stays: changing it applies a mask to the active image."""
        pal = self._PALETTE_DEFAULTS.get(self.combo_mode.currentText())
        if pal in SLAP_PALETTES:
            self.combo_palette.setCurrentText(pal)      # updates the description

    # ─────────────────────────────────────────────────────────
    # Tool triggering
    # ─────────────────────────────────────────────────────────

    def _trigger(self, command_id: str):
        """
        Fire a SASpro tool by command_id — same mechanism as the Workflow
        Assistant's _run_selected_step() so the two systems stay in sync.
        """
        from setiastro.saspro.workflows import _find_action_by_command_id
        action = _find_action_by_command_id(self.main, command_id)
        if action is None:
            self._status(self.tr("Could not find tool: {0}").format(command_id))
            QMessageBox.warning(
                self,
                "SLaP Toolkit",
                self.tr("Could not find the tool action for command_id:\n"
                        "\n"
                        "{0}\n"
                        "\n"
                        "Make sure the tool is registered in the SASpro toolbar.").format(command_id),
            )
            return
        try:
            action.trigger()
            self._status(self.tr("Opened: {0}").format(action.text() or command_id))
        except Exception as e:
            self._status(self.tr("Error: {0}").format(e))
            QMessageBox.critical(self, "SLaP Toolkit", self.tr("Error opening tool:\n\n{0}").format(e))

    def _status(self, msg: str, *, sticky: bool = False):
        """Show ``msg``; it clears after 4 s unless ``sticky`` (an instruction
        that stays until its step is done, or until the next message)."""
        self.lbl_status.setText(msg)
        self._status_sticky = bool(sticky)
        if sticky:
            self._status_timer.stop()
        else:
            self._status_timer.start()   # restarts if already running

    def _clear_status(self):
        try:
            self.lbl_status.setText(self.tr("Ready."))
        except RuntimeError:
            pass

    def closeEvent(self, event):
        self._status_timer.stop()    # cancel before widgets are destroyed
        self._save_geometry()
        try:
            if getattr(self.main, "_slap_dialog", None) is self:
                self.main._slap_dialog = None
        except Exception:
            pass

    # ─────────────────────────────────────────────────────────
    # Workflow integration
    # ─────────────────────────────────────────────────────────

    def _open_workflow(self):
        """
        Load the matching canned workflow for the current mode into
        the Workflow Assistant (full dialog) and bring it to the front.
        """
        mode = self.combo_mode.currentText()
        mode_to_wf_name = {
            "Solar — Surface":              "SLaP — Solar Surface",
            "Solar — Surface + Prominence": "SLaP — Solar Surface + Prominence",
            "Solar — Prominence Only":      "SLaP — Solar Prominence Only",
            "Lunar":                        "SLaP — Lunar",
            "Planetary":                    "SLaP — Planetary",
        }
        wf_name = mode_to_wf_name.get(mode)
        if not wf_name:
            return

        workflows = slap_canned_workflows()
        target = next((w for w in workflows if w.name == wf_name), None)
        if target is None:
            return

        from setiastro.saspro.workflows import show_workflow_dialog
        show_workflow_dialog(self.main)

        dlg = getattr(self.main, "_workflow_dialog", None)
        if dlg is not None:
            dlg.load_workflow_definition(target)
            self._status(self.tr("Loaded workflow: {0}").format(wf_name))

    # ─────────────────────────────────────────────────────────
    # Geometry / state persistence
    # ─────────────────────────────────────────────────────────

    def _save_mode(self):
        if self.settings is None:
            return
        try:
            self.settings.setValue(
                "slap_toolkit/mode",
                self.combo_mode.currentText()
            )
        except Exception:
            pass

    def _restore_geometry(self):
        if self.settings is None:
            return
        try:
            g = self.settings.value("slap_toolkit/geometry")
            if g:
                self.restoreGeometry(g)
            mode = self.settings.value("slap_toolkit/mode", "")
            if mode in SLAP_MODES:
                # quietly: __init__ runs _on_mode_changed once afterwards
                # (it applies the mode's mask when an image is open)
                self.combo_mode.blockSignals(True)
                self.combo_mode.setCurrentText(mode)
                self.combo_mode.blockSignals(False)
        except Exception:
            pass

    def _save_geometry(self):
        if self.settings is None:
            return
        try:
            self.settings.setValue("slap_toolkit/geometry", self.saveGeometry())
        except Exception:
            pass

    def closeEvent(self, event):
        self._save_geometry()
        try:
            if getattr(self.main, "_slap_dialog", None) is self:
                self.main._slap_dialog = None
        except Exception:
            pass
        super().closeEvent(event)


# ─────────────────────────────────────────────────────────────
# Public entry point
# ─────────────────────────────────────────────────────────────

def show_slap_toolkit(main):
    """
    Open (or raise) the SLaP Toolkit panel.
    Call this from main_window.py:

        from setiastro.saspro.slap_toolkit import show_slap_toolkit
        show_slap_toolkit(self)

    And wire it to a menu/toolbar action with command_id = "slap_toolkit".
    """
    dlg = getattr(main, "_slap_dialog", None)
    if dlg is None:
        dlg = SLaPToolkitDialog(main, parent=main)
        main._slap_dialog = dlg

    dlg.show()
    dlg.raise_()
    dlg.activateWindow()