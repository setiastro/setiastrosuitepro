# src/setiastro/saspro/tool_specs/stat_stretch.py
"""
Statistical Stretch: what the tool is (name, options, aliases), with no numpy/cv2 and no code
that runs it. Importing this registers the tool; `tool_cores/stat_stretch.py` is imported
the first time the tool is run and binds the real functions (see ops.tool_registry.declare).
"""
from __future__ import annotations

from setiastro.saspro.ops.tool_registry import Param, declare

PARAMS = [
    Param("target_median", "float", 0.25, "Background median after the stretch.", min=0.001, max=0.99),
    Param("linked", "bool", False, "Colour: stretch the channels together (true) or each on its own (false)."),
    Param("normalize", "bool", False, "Scale the result so its maximum is 1."),
    Param("blackpoint_sigma", "float", 5.0, "Black point at the median minus this many noise sigmas.",
          min=0.5, max=10.0),
    Param("no_black_clip", "bool", False, "Use the image minimum as the black point, clipping nothing."),
    Param("hdr_compress", "bool", False, "Compress the highlights."),
    Param("hdr_amount", "float", 0.15, "Highlight compression strength.", min=0.0, max=1.0),
    Param("hdr_knee", "float", "target_median + 0.10", "Level where highlight compression starts "
          "(the dialog's knee follows the target the same way).", min=0.10, max=0.95),
    Param("luma_only", "bool", False, "Colour: stretch luminance only, keeping colour ratios."),
    Param("luma_mode", "str", "rec709", "Luminance weights for --luma-only: rec709, rec601, rec2020, "
          "equal, max, median, snr, or a sensor profile (an unknown name uses rec709)."),
    Param("luma_blend", "float", 0.6, "With --luma-only: 0 = linked stretch, 1 = pure luminance.",
          min=0.0, max=1.0),
    Param("apply_curves", "bool", False, "Add a curves boost after the stretch."),
    Param("curves_boost", "float", 0.2, "Curves boost strength.", min=0.0, max=1.0),
    Param("match_mode", "choice", "off", "Match the result to --reference: background = stretch with the "
          "other settings, then move the sky onto the reference's sky; statistics = the stretch is solved so the "
          "brightness percentiles follow the reference's, and of the other settings only --linked is used.", choices=("off", "background", "statistics")),
    Param("match_reference", "str", "", "The already stretched picture to match: an image file, or, in "
          "SASpro, the name of an open view.", flag="--reference"),
]


DECL = declare(
    'stat_stretch', 'Statistical Stretch',
    'stretch to a target background median, with optional highlight compression.',
    hooks=('core', 'step_name', 'describe', 'log_line'),
    params=PARAMS,
    aliases=['statistical_stretch', 'statstretch', 'stretch'],
)
