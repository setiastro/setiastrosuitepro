# src/setiastro/saspro/tool_cores/__init__.py
"""
Migrated tools: one module each. Importing this package registers every tool with
`ops.tool_registry` WITHOUT importing the cores: each tool is declared by a light
`tool_specs/<tool>.py` (name, options, aliases; no numpy/cv2), whose `core`, `step_name`,
`describe`, ... are lazy proxies. `tool_cores/<tool>.py` is imported the first time one
of them is used, and binds the real functions to the same spec.

A new tool: write `tool_specs/<tool>.py` and `tool_cores/<tool>.py`, then list the tool
in `TOOL_MODULES` below (tests/tool_layer/test_lazy_tool_cores.py fails if you forget).
Tools not listed here keep their hand-written entry in process_cli.py.
"""
from __future__ import annotations

import importlib

# One name per line, in migration order: a tool's commit appends its line (no reordering).
TOOL_MODULES: tuple[str, ...] = (
    "stat_stretch",
    "star_stretch",
    "halo_b_gon",
    "levels",
    "curves",
    "pedestal",
    "abe",
    "background_neutral",
    "white_balance",
    "remove_green",
    "rgb_align",
    "satchroma",
    "clahe",
    "texture_clarity",
    "morphology",
    "wavescale_hdr",
    "wavescale_dark_enhance",
    "banding_blaster",
)

for _name in TOOL_MODULES:
    importlib.import_module(f"setiastro.saspro.tool_specs.{_name}")
