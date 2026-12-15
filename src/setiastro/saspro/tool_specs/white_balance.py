# src/setiastro/saspro/tool_specs/white_balance.py
"""
White Balance: what the tool is (name, options, aliases), with no numpy/cv2 and no code
that runs it. Importing this registers the tool; `tool_cores/white_balance.py` is imported
the first time the tool is run and binds the real functions (see ops.tool_registry.declare).
"""
from __future__ import annotations

from setiastro.saspro.ops.tool_registry import Param, declare

PARAMS = [
    Param("mode", "choice", "star", "star: make the median star neutral (the background is neutralised "
          "too); auto: gray world; manual: --r-gain/--g-gain/--b-gain.",
          choices=["star", "auto", "manual"]),
    Param("auto_sigma", "bool", True, "Star mode: choose the detection threshold automatically."),
    Param("threshold", "float", 50.0, "Star mode: detection threshold in sigmas, used when "
          "--auto-sigma is false.", min=0.5),
    Param("auto_sigma_min_stars", "int", 1200, "Star mode: stars the automatic threshold aims for.",
          min=1),
    Param("use_color_matrix", "bool", False, "Star mode: also fit a 3x3 colour matrix to the stars."),
    Param("matrix_strength", "float", 0.7, "How much of the colour matrix to apply.", min=0.0, max=1.0),
    Param("r_gain", "float", 1.0, "Manual mode: red gain.", min=0.0),
    Param("g_gain", "float", 1.0, "Manual mode: green gain.", min=0.0),
    Param("b_gain", "float", 1.0, "Manual mode: blue gain.", min=0.0),
]


DECL = declare(
    'white_balance', 'White Balance',
    'star-based (default), gray-world or manual white balance.',
    hooks=('core', 'step_name', 'describe', 'edit_metadata'),
    run='_run',
    params=PARAMS,
    aliases=['wb', 'whitebalance', 'star_white_balance'],
    supports_mono=False,      # the core refuses a mono image
    notes=('If star detection fails, the tool falls back to gray world and the run reports a '
 'warning.'),
)
