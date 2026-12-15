# src/setiastro/saspro/tool_specs/morphology.py
"""
Morphological Operations: what the tool is (name, options, aliases), with no numpy/cv2 and no code
that runs it. Importing this registers the tool; `tool_cores/morphology.py` is imported
the first time the tool is run and binds the real functions (see ops.tool_registry.declare).
"""
from __future__ import annotations

from setiastro.saspro.ops.tool_registry import Param, declare

PARAMS = [
    Param("operation", "choice", "erosion", "erosion, dilation, opening or closing.",
          choices=["erosion", "dilation", "opening", "closing"]),
    Param("kernel", "int", 3, "Kernel diameter in pixels (even sizes round up).", min=1, max=31),
    Param("iterations", "int", 1, "Times the operation is repeated.", min=1, max=10),
]


DECL = declare(
    'morphology', 'Morphological Operations',
    'erosion, dilation, opening or closing with an elliptical kernel.',
    hooks=('core', 'step_name', 'describe'),
    run='run',
    params=PARAMS,
    aliases=['morph', 'morphological'],
)
