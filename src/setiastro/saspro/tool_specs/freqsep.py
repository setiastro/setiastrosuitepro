# src/setiastro/saspro/tool_specs/freqsep.py
"""
Frequency Separation: what the tool is (name, options, aliases), with no numpy/cv2 and no code
that runs it. Importing this registers the tool; `tool_cores/freqsep.py` is imported
the first time the tool is run and binds the real functions (see ops.tool_registry.declare).
"""
from __future__ import annotations

from setiastro.saspro.ops.tool_registry import Param, declare

METHODS = ("gaussian", "median", "bilateral")

PARAMS = [
    Param("method", "choice", "gaussian", "How the smooth tone layer is made: gaussian = an even blur; "
          "median = ignores small things such as stars; bilateral = does not blur across edges.", choices=METHODS),
    Param("radius", "float", 10.0, "Where the image is split, in pixels: detail smaller than this goes to the "
          "detail layer, the rest to the tone layer.", min=0.5, max=100.0),
    Param("tolerance", "float", 50.0, "With --method bilateral: how strong an edge may be and still be blurred, "
          "in percent. Lower keeps weaker edges.", min=1.0, max=100.0),
    Param("detail", "float", 1.0, "Strength of the whole detail layer: 1 = unchanged, 0 = none.", min=0.0, max=3.0),
    Param("fine", "float", 1.0, "Strength of the finest detail only, about 1 to 4 pixels: 1 = unchanged.",
          min=0.0, max=3.0),
    Param("denoise", "float", 0.0, "Noise reduction in the detail layer: 0 = none, 1 = strongest.", min=0.0, max=1.0),
    Param("smooth", "float", 0.0, "Evens out blotches in the tone layer, in pixels. Stars and edges "
          "stay where they are.", min=0.0, max=100.0),
    Param("color", "float", 1.0, "Colour saturation of the tone layer: 1 = unchanged, 0 = grey.", min=0.0, max=3.0),
]


DECL = declare(
    'freqsep', 'Frequency Separation',
    'split the image into fine detail and smooth tone, adjust each on its own and put them back together.',
    hooks=('core', 'step_name', 'describe', 'log_line'),
    params=PARAMS,
    aliases=['frequency_separation', 'frequencyseparation', 'freq_sep'],
)
