# src/setiastro/saspro/tool_specs/clahe.py
"""
CLAHE: what the tool is (name, options, aliases), with no numpy/cv2 and no code
that runs it. Importing this registers the tool; `tool_cores/clahe.py` is imported
the first time the tool is run and binds the real functions (see ops.tool_registry.declare).
"""
from __future__ import annotations

from setiastro.saspro.ops.tool_registry import Param, declare

PARAMS = [
    Param("clip_limit", "float", 2.0, "Contrast limit.", min=0.1, max=20.0),
    Param("tile_px", "int", 128, "Tile size in pixels (the dialog's setting); overrides --tile.",
          min=8, max=4096),
    Param("tile", "int", "not set", "Older presets' tiles across the short side; used only "
          "when --tile-px is not given.", min=2, max=128),
    Param("blend", "float", 1.0, "Mix with the original (1 = full effect).", min=0.0, max=1.0),
    Param("precision", "choice", "16", "Working precision in bits: 16 or 8.", choices=["16", "8"]),
]


DECL = declare(
    'clahe', 'CLAHE',
    'contrast-limited adaptive histogram equalisation.',
    hooks=('core', 'step_name', 'describe'),
    run='run',
    params=PARAMS,
)
