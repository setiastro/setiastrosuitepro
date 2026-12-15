# src/setiastro/saspro/tool_specs/banding_blaster.py
"""
Banding Blaster: what the tool is (name, options, aliases), with no numpy/cv2 and no code
that runs it. Importing this registers the tool; `tool_cores/banding_blaster.py` is imported
the first time the tool is run and binds the real functions (see ops.tool_registry.declare).
"""
from __future__ import annotations

from setiastro.saspro.ops.tool_registry import Param, declare

PARAMS = [
    Param("direction", "choice", "horizontal", "horizontal: row banding (Canon DSLRs); "
          "vertical: column banding.", choices=["horizontal", "vertical"]),
    Param("amount", "float", 1.0, "Strength; 1 brings each row's median to the image median.",
          min=0.0, max=4.0),
    Param("protect_highlights", "bool", True, "Leave stars and bright cores out of the row medians."),
    Param("sigma", "float", 1.0, "With --protect-highlights: how far above the median a pixel is "
          "left out, in robust sigmas. Lower leaves out more.", min=0.01, max=5.0),
]


DECL = declare(
    'banding_blaster', 'Banding Blaster',
    'reduce row (horizontal) or column (vertical) banding.',
    hooks=('core', 'step_name', 'describe', 'edit_metadata'),
    run='_run',
    params=PARAMS,
    aliases=['banding', 'banding_reduction'],
    honors_mask=False,
)
