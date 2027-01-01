# src/setiastro/saspro/tool_specs/satchroma.py
"""
Saturation / Chroma: what the tool is (name, options, aliases), with no numpy/cv2 and no code
that runs it. Importing this registers the tool; `tool_cores/satchroma.py` is imported
the first time the tool is run and binds the real functions (see ops.tool_registry.declare).
"""
from __future__ import annotations

from setiastro.saspro.ops.tool_registry import Param, declare

PARAMS = [
    Param("mode", "str", "saturation", "saturation (HSV) or chroma (Lab)."),
    Param("strength", "float", 1.0, "Scales the whole curve (1 = as given).", min=0.0, max=3.0),
    Param("points", "json", "flat", "Hue curve [[hue, multiplier], ...]: hue 0..1 (0 red, 1/6 yellow, "
          "1/3 green, 1/2 cyan, 2/3 blue, 5/6 magenta, 1 red), multiplier 0..3 (1 = unchanged). "
          "Default: flat at 1."),
]


DECL = declare(
    'satchroma', 'Saturation / Chroma',
    'hue-selective saturation (HSV) or chroma (Lab) adjustment.',
    hooks=('core', 'step_name', 'describe'),
    run='run',
    params=PARAMS,
    aliases=['saturation', 'saturation_chroma', 'sat_chroma'],
    supports_mono=False,      # the command line and scripts refuse a mono image
    notes='Mono images are refused: there is no colour to adjust.',
)
