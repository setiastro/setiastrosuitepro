# src/setiastro/saspro/tool_specs/remove_green.py
"""
Remove Green (SCNR): what the tool is (name, options, aliases), with no numpy/cv2 and no code
that runs it. Importing this registers the tool; `tool_cores/remove_green.py` is imported
the first time the tool is run and binds the real functions (see ops.tool_registry.declare).
"""
from __future__ import annotations

from setiastro.saspro.ops.tool_registry import Param, declare

PARAMS = [
    Param("amount", "float", 1.0, "How much of the excess to remove.", min=0.0, max=1.0),
    Param("mode", "choice", "avg", "The neutral level: avg (mean of the other two), max (the larger) or "
          "min (the smaller).", choices=["avg", "max", "min"]),
    Param("preserve_lightness", "bool", True, "Rescale so luminance is unchanged."),
    Param("channel", "choice", "G", "Channel to limit: R, G, B, or C, M, Y.",
          choices=["R", "G", "B", "C", "M", "Y"]),
]


DECL = declare(
    'remove_green', 'Remove Green (SCNR)',
    'limit one channel (green by default) to a neutral level set by the other two.',
    hooks=('core', 'step_name', 'describe', 'edit_metadata'),
    run='_run',
    params=PARAMS,
    aliases=['scnr', 'removegreen'],
    supports_mono=False,      # the core refuses a mono image
)
