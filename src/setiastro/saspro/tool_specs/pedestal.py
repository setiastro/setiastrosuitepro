# src/setiastro/saspro/tool_specs/pedestal.py
"""
Remove Pedestal: what the tool is (name, options, aliases), with no numpy/cv2 and no code
that runs it. Importing this registers the tool; `tool_cores/pedestal.py` is imported
the first time the tool is run and binds the real functions (see ops.tool_registry.declare).
"""
from __future__ import annotations

from setiastro.saspro.ops.tool_registry import Param, declare

PARAMS = [
    Param("mode", "choice", "min", "What to subtract: min (the minimum), percentile (a low "
          "percentile, ignoring outliers) or first_nonzero (the smallest value above zero).",
          choices=["min", "percentile", "first_nonzero"]),
    Param("percentile", "float", 0.1, "For --mode percentile: 0.1 means the 0.1th percentile.",
          min=0.0, max=50.0),
    Param("per_channel", "bool", True, "Each channel its own value (true) or one value for all (false)."),
]


DECL = declare(
    'pedestal', 'Remove Pedestal',
    "subtract each channel's floor so the darkest pixels sit at zero.",
    hooks=('core', 'step_name', 'describe'),
    params=PARAMS,
    aliases=['remove_pedestal', 'pedestal_removal'],
    honors_mask=False,
)
