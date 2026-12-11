# src/setiastro/saspro/tool_specs/background_neutral.py
"""
Background Neutralization: what the tool is (name, options, aliases), with no numpy/cv2 and no code
that runs it. Importing this registers the tool; `tool_cores/background_neutral.py` is imported
the first time the tool is run and binds the real functions (see ops.tool_registry.declare).
"""
from __future__ import annotations

from setiastro.saspro.ops.tool_registry import Param, declare

PARAMS = [
    Param("mode", "choice", "auto", "auto finds a dark background box itself; rect uses --rect.",
          choices=["auto", "rect"]),
    Param("rect_norm", "json", "none", "Background-only box for --mode rect: [x, y, width, height] as "
          "fractions 0..1 of the image.", flag="--rect"),
]


DECL = declare(
    'background_neutral', 'Background Neutralization',
    'make the sky background neutral grey.',
    hooks=('core', 'step_name', 'describe'),
    run='_run',
    params=PARAMS,
    aliases=['bn', 'background_neutralization', 'backgroundneutral'],
    supports_mono=False,      # the core refuses a mono image
)
