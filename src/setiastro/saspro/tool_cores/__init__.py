# src/setiastro/saspro/tool_cores/__init__.py
"""
Migrated tools: one module each. Importing this package registers every tool with
`ops.tool_registry` WITHOUT importing the cores: each tool is declared by a light
`tool_specs/<tool>.py` (name, options, aliases; no numpy/cv2), whose `core`, `step_name`,
`describe`, ... are lazy proxies. `tool_cores/<tool>.py` is imported the first time one
of them is used, and binds the real functions to the same spec.

A new tool: write `tool_specs/<tool>.py` and `tool_cores/<tool>.py`, then list the tool
in `TOOL_MODULES` below (tests/tool_layer/test_lazy_tool_cores.py fails if you forget).
"""
from __future__ import annotations

import importlib

TOOL_MODULES = (
    "abe", "background_neutral", "banding_blaster", "clahe", "curves", "halo_b_gon",
    "levels", "morphology", "pedestal", "remove_green", "rgb_align", "satchroma",
    "star_stretch", "stat_stretch", "texture_clarity", "wavescale_dark_enhance",
    "wavescale_hdr", "white_balance",
)

for _name in TOOL_MODULES:
    importlib.import_module(f"setiastro.saspro.tool_specs.{_name}")
