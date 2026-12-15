# src/setiastro/saspro/tool_specs/texture_clarity.py
"""
Texture & Clarity: what the tool is (name, options, aliases), with no numpy/cv2 and no code
that runs it. Importing this registers the tool; `tool_cores/texture_clarity.py` is imported
the first time the tool is run and binds the real functions (see ops.tool_registry.declare).
"""
from __future__ import annotations

from setiastro.saspro.ops.tool_registry import Param, declare

PARAMS = [
    Param("t_amt", "float", 0.0, "Texture amount (negative softens).", min=-1.0, max=1.0, flag="--texture"),
    Param("t_rad", "float", 1.0, "Texture radius.", min=0.1, max=10.0, flag="--texture-radius"),
    Param("u_amt", "float", 0.0, "Unsharp mask amount.", min=0.0, max=2.0, flag="--unsharp"),
    Param("u_rad", "float", 2.0, "Unsharp mask radius.", min=0.1, max=10.0, flag="--unsharp-radius"),
    Param("u_thr", "float", 0.0, "Unsharp mask threshold.", min=0.0, max=0.1, flag="--unsharp-threshold"),
    Param("c_amt", "float", 0.0, "Clarity amount (negative softens).", min=-1.0, max=1.0, flag="--clarity"),
    Param("c_rad", "float", 3.0, "Clarity radius.", min=0.1, max=10.0, flag="--clarity-radius"),
    Param("mask_str", "float", 1.0, "Midtone weighting: 1 = midtones only, 0 = everywhere.",
          min=0.0, max=1.0, flag="--midtone-mask"),
    Param("dh_amt", "float", 0.0, "Dehaze amount: darkens the haze veil over the whole image "
          "and deepens colour, without clipping.", min=0.0, max=1.0, flag="--dehaze"),
]


DECL = declare(
    'texture_clarity', 'Texture & Clarity',
    ('texture (band-pass), unsharp mask and clarity (local contrast), weighted to the '
 'midtones; dehaze over the whole image.'),
    hooks=('core', 'step_name', 'describe', 'edit_metadata'),
    run='run',
    params=PARAMS,
    aliases=['textureclarity', 'texture', 'clarity'],
)
