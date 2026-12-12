# src/setiastro/saspro/tool_specs/abe.py
"""
Automatic Background Extraction: what the tool is (name, options, aliases), with no numpy/cv2 and no code
that runs it. Importing this registers the tool; `tool_cores/abe.py` is imported
the first time the tool is run and binds the real functions (see ops.tool_registry.declare).
"""
from __future__ import annotations

from setiastro.saspro.ops.tool_registry import Param, declare

PARAMS = [
    Param("degree", "int", 2, "Polynomial degree of the background model (0 = RBF surface only).",
          min=0, max=6),
    Param("samples", "int", 120, "Background sample points.", min=20, max=100000),
    Param("downsample", "int", 4, "Fit at 1/N resolution.", min=1, max=64),
    Param("patch", "int", 15, "Sample patch size in pixels.", min=5, max=151),
    Param("rbf", "bool", True, "Add an RBF surface for local structure."),
    Param("rbf_smooth", "float", 1.0, "RBF smoothing.", min=0.0),
    Param("correction_mode", "choice", "subtract", "subtract for additive gradients (light pollution), "
          "divide for multiplicative ones (vignetting).", choices=["subtract", "divide"]),
    Param("make_background_doc", "bool", False, "Also write the background model, as "
          "<output name>_<model name>.<ext>.", flag="--save-background"),
    Param("manual_points", "json", "none", "Sample at these [[x, y], ...] image pixels instead of "
          "choosing points automatically.", flag="--points"),
]


DECL = declare(
    'abe', 'Automatic Background Extraction',
    'fit and remove a smooth background gradient.',
    hooks=('core', 'step_name', 'describe', 'edit_metadata'),
    run='_run',
    params=PARAMS,
    aliases=['automatic_background_extraction', 'background_extraction'],
    notes=('The multi-scale gradient option (preset key "multiscale") can be given through '
 '--preset.'),
)
