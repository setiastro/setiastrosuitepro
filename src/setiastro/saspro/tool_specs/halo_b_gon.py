# src/setiastro/saspro/tool_specs/halo_b_gon.py
"""
Halo-B-Gon: what the tool is (name, options, aliases), with no numpy/cv2 and no code
that runs it. Importing this registers the tool; `tool_cores/halo_b_gon.py` is imported
the first time the tool is run and binds the real functions (see ops.tool_registry.declare).
"""
from __future__ import annotations

from setiastro.saspro.ops.tool_registry import Param, declare

PARAMS = [
    Param("reduction", "int", 0, "Strength: 0 extra low, 1 low, 2 medium, 3 high.", min=0, max=3),
    Param("linear", "bool", False, "The image is linear (not yet stretched)."),
]


DECL = declare(
    'halo_b_gon', 'Halo-B-Gon',
    'reduce star halos.',
    hooks=('core', 'step_name', 'describe'),
    run='_run',
    params=PARAMS,
    aliases=['halobgon', 'halo_reduction', 'halo'],
    honors_mask=False,
)
