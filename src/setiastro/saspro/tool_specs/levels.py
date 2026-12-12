# src/setiastro/saspro/tool_specs/levels.py
"""
Histogram Transform: what the tool is (name, options, aliases), with no numpy/cv2 and no code
that runs it. Importing this registers the tool; `tool_cores/levels.py` is imported
the first time the tool is run and binds the real functions (see ops.tool_registry.declare).
"""
from __future__ import annotations

from setiastro.saspro.ops.tool_registry import Param, declare

PARAMS = [
    Param("black", "float", 0.0, "Shadows clipping point.", min=0.0, max=1.0),
    Param("mid", "float", 0.5, "Midtones balance, applied after the black/white rescale. Below 0.5 "
          "brightens, above darkens.", min=0.0001, max=0.9999),
    Param("white", "float", 1.0, "Highlights clipping point.", min=0.0, max=1.0),
    Param("channel", "choice", "K", "K = every channel (the dialog's default for colour), L = luminance "
          "(keeps colour ratios), or one of R, G, B. Ignored for mono.", choices=["K", "L", "R", "G", "B"]),
]


DECL = declare(
    'levels', 'Histogram Transform',
    'black point, midtone and white point (Histogram Transform Pro).',
    hooks=('core', 'step_name', 'describe'),
    params=PARAMS,
    aliases=['histogram_transform', 'histogram_transform_pro', 'htp', 'histogram'],
    honors_mask=False,
    scale_float_source=False,     # the dialog and shortcuts clip float data; they never rescale it
)
