# src/setiastro/saspro/tool_specs/wavescale_dark_enhance.py
"""
WaveScale Dark Enhancer: what the tool is (name, options, aliases), with no numpy/cv2 and no code
that runs it. Importing this registers the tool; `tool_cores/wavescale_dark_enhance.py` is imported
the first time the tool is run and binds the real functions (see ops.tool_registry.declare).
"""
from __future__ import annotations

from setiastro.saspro.ops.tool_registry import Param, declare

PARAMS = [
    Param("n_scales", "int", 6, "Number of wavelet scales.", min=2, max=10),
    Param("boost_factor", "float", 5.0, "Dark-structure boost.", min=0.1, max=10.0),
    Param("mask_gamma", "float", 1.0, "Gamma on the darkness mask.", min=0.1, max=10.0),
    Param("iterations", "int", 2, "Enhancement passes.", min=1, max=10),
    Param("amount", "float", 1.0, "Mix with the original (1 = full effect).", min=0.0, max=1.0),
]


DECL = declare(
    'wavescale_dark_enhance', 'WaveScale Dark Enhancer',
    'bring out dark structure (dust lanes, dark nebulae) across wavelet scales.',
    hooks=('core', 'step_name', 'describe'),
    run='_run',
    params=PARAMS,
    aliases=['dark_enhance', 'wavescale_de', 'wavescalede', 'dse', 'wavescaledarkenhance'],
    mask=("the darkness mask the enhancement used (the app's mask window; with several "
 "iterations, the last pass's)"),
    honors_mask=False,
)
