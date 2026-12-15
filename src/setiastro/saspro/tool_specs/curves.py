# src/setiastro/saspro/tool_specs/curves.py
"""
Curves: what the tool is (name, options, aliases), with no numpy/cv2 and no code
that runs it. Importing this registers the tool; `tool_cores/curves.py` is imported
the first time the tool is run and binds the real functions (see ops.tool_registry.declare).
"""
from __future__ import annotations

from setiastro.saspro.ops.tool_registry import Param, declare

PARAMS = [
    Param("mode", "str", "k", "Channel the curve acts on: k (every channel), r, g, b, lab-l, lab-a, "
          "lab-b, chroma or saturation. A mono image has only k and lab-l (through L* lightness); "
          "any other mode acts as k there."),
    Param("shape", "str", "linear", "Built-in curve: linear, s_mild, s_med, s_strong, lift_shadows, "
          "crush_shadows, fade_blacks, rolloff_highlights, flatten."),
    Param("amount", "float", 1.0, "Strength of --shape (1 = the full shape).",
          min=0.0, max=1.0),
    Param("points_norm", "json", "none", "Your own curve instead of --shape: [[x, y], ...] in 0..1. "
          "(0, 0) and (1, 1) are added if missing, unless the first point is on y = 0 (a moved "
          "black point) or the last on y = 1 (a moved white point), as the editor draws it.",
          flag="--points"),
]


DECL = declare(
    'curves', 'Curves',
    'a tone curve from a built-in shape or your own points.',
    hooks=('core', 'step_name', 'describe'),
    params=PARAMS,
    aliases=['curve'],
    notes=('A multi-channel curve saved by the Curves tool (its preset has "kind": '
 '"curves_multi") can be given whole with --preset; --mode/--shape/--points are then '
 'ignored.'),
    honors_mask=False,
)
