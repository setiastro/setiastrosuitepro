# src/setiastro/saspro/tool_specs/star_stretch.py
"""
Star Stretch: what the tool is (name, options, aliases), with no numpy/cv2 and no code
that runs it. Importing this registers the tool; `tool_cores/star_stretch.py` is imported
the first time the tool is run and binds the real functions (see ops.tool_registry.declare).
"""
from __future__ import annotations

from setiastro.saspro.ops.tool_registry import Param, declare

PARAMS = [
    Param("stretch_factor", "float", 5.0, "Stretch strength (0 = none).", min=0.0, max=8.0),
    Param("color_boost", "float", 1.0, "Colour saturation (1 = unchanged).", min=0.0, max=2.0),
    Param("scnr_green", "bool", False, "Remove a green cast (green limited to the mean of red and blue)."),
]


DECL = declare(
    'star_stretch', 'Star Stretch',
    'strong non-linear stretch suited to star-only images.',
    hooks=('core', 'step_name', 'describe'),
    params=PARAMS,
    aliases=['starstretch'],
    honors_mask=False,
)
