# src/setiastro/saspro/tool_specs/wavescale_hdr.py
"""
WaveScale HDR: what the tool is (name, options, aliases), with no numpy/cv2 and no code
that runs it. Importing this registers the tool; `tool_cores/wavescale_hdr.py` is imported
the first time the tool is run and binds the real functions (see ops.tool_registry.declare).
"""
from __future__ import annotations

from setiastro.saspro.ops.tool_registry import Param, declare

PARAMS = [
    Param("n_scales", "int", 5, "Number of wavelet scales.", min=2, max=10),
    Param("compression_factor", "float", 1.5, "Coarse-scale compression.", min=0.1, max=5.0),
    Param("mask_gamma", "float", 5.0, "Gamma on the luminance mask; higher confines the effect to the "
          "brightest areas.", min=0.1, max=10.0),
    Param("dim_gamma", "float", 0.0, "Dimming: exponent of the final curve on the areas the tool worked on "
          "(1 = no dimming, higher = darker). 0 = automatic, 1 + 0.2 x scales.", min=0.0, max=4.0),
    Param("amount", "float", 1.0, "Mix with the original (1 = full effect).", min=0.0, max=1.0),
]


DECL = declare(
    'wavescale_hdr', 'WaveScale HDR',
    'compress bright structure across wavelet scales (HDR).',
    hooks=('core', 'step_name'),
    run='_run',
    params=PARAMS,
    aliases=['hdr', 'wavescalehdr'],
    mask="the luminance mask the HDR blend used (the app's HDR Mask window)",
    honors_mask=False,
)
