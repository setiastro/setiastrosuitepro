# src/setiastro/saspro/tool_specs/rgb_align.py
"""
RGB Align: what the tool is (name, options, aliases), with no numpy/cv2 and no code
that runs it. Importing this registers the tool; `tool_cores/rgb_align.py` is imported
the first time the tool is run and binds the real functions (see ops.tool_registry.declare).
"""
from __future__ import annotations

from setiastro.saspro.ops.tool_registry import Param, declare

PARAMS = [
    Param("model", "choice", "edge", "edge (star matching, homography), homography, affine, poly3, poly4, "
          "or planet-centroid (translation only, for planetary discs).",
          choices=["edge", "homography", "affine", "poly3", "poly4", "planet-centroid"]),
    Param("sep_sigma", "float", 3.0, "Lowest SEP sigma for --model edge, used only when a frame has "
          "too few clean stars to pair directly (sigma then steps down 100, 50, 20, 10, 5, 3).",
          min=0.5, max=50.0),
]


DECL = declare(
    'rgb_align', 'RGB Align',
    'register the red and blue channels onto green.',
    hooks=('core', 'step_name'),
    run='_run',
    params=PARAMS,
    aliases=['rgbalign', 'channel_align'],
    honors_mask=False,
    supports_mono=False,      # the core refuses a mono image
    needs_stars=True,
)
