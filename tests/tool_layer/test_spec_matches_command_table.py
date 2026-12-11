# tests/tool_layer/test_spec_matches_command_table.py
"""
Every migrated tool is described once, in tool_specs/<tool>.py (a ToolSpec). The older table in
ops/commands.py (CommandSpec / PresetSpec) still describes the same tools for the app's shortcuts
and scripting, and the two do not fully agree today.

`compare_with_command_spec` lists the disagreements. This test pins the list per tool: a NEW
disagreement (someone edits one description and not the other) fails, and a disagreement that has
been resolved must be removed from KNOWN_DIFFERENCES below (the test fails until it is).
"""
from __future__ import annotations

import pytest

from setiastro.saspro import tool_cores
from setiastro.saspro.ops.tool_command_adapter import compare_with_command_spec
from setiastro.saspro.ops.tool_registry import TOOLS

# The disagreements that exist TODAY between each ToolSpec and ops/commands.py (the specs moved
# the dialogs' Param lists unchanged; ops/commands.py was left as it was). The maintainer decides,
# per tool, whether to fix the ToolSpec or ops/commands.py; whichever is chosen, delete the entries
# it resolves. Do not add entries to make a new disagreement pass: reconcile the two descriptions.
KNOWN_DIFFERENCES: dict[str, list[str]] = {
    "stat_stretch": [
        "stat_stretch: preset key 'blackpoint_sigma' is in the ToolSpec but not in the CommandSpec",
        "stat_stretch: preset key 'no_black_clip' is in the ToolSpec but not in the CommandSpec",
        "stat_stretch: preset key 'hdr_compress' is in the ToolSpec but not in the CommandSpec",
        "stat_stretch: preset key 'hdr_amount' is in the ToolSpec but not in the CommandSpec",
        "stat_stretch: preset key 'hdr_knee' is in the ToolSpec but not in the CommandSpec",
        "stat_stretch: preset key 'luma_only' is in the ToolSpec but not in the CommandSpec",
        "stat_stretch: preset key 'luma_mode' is in the ToolSpec but not in the CommandSpec",
        "stat_stretch: preset key 'luma_blend' is in the ToolSpec but not in the CommandSpec",
        'stat_stretch.target_median: min differs (tool 0.001, command 0.0)',
        'stat_stretch.target_median: max differs (tool 0.99, command 1.0)',
        'stat_stretch.linked: default differs (tool False, command True)',
        'stat_stretch.normalize: default differs (tool False, command True)',
        'stat_stretch.curves_boost: default differs (tool 0.2, command 0.0)',
    ],
    "star_stretch": [
        'star_stretch: supports_nonlinear differs (tool True, command False)',
    ],
    "halo_b_gon": [],
    "levels": [
        'levels: no CommandSpec is registered in ops/commands.py',
    ],
    "curves": [
        "curves: preset key 'points_scene' is in the CommandSpec but not in the ToolSpec",
        "curves.mode: type differs (tool 'str', command 'enum')",
        "curves.mode: default differs (tool 'k', command 'K (Brightness)')",
        "curves.mode: choices differ (tool None, command ['K (Brightness)', 'R', 'G', 'B', 'L*', 'a*', 'b*', 'Chroma', 'Saturation'])",
        "curves.shape: type differs (tool 'str', command 'enum')",
        "curves.shape: choices differ (tool None, command ['linear', 's_mild', 's_med', 's_strong', 'lift_shadows', 'crush_shadows', 'fade_blacks', 'rolloff_highlights', 'flatten', 'custom'])",
        "curves.points_norm: default differs (tool 'none', command None)",
    ],
    "pedestal": [
        'pedestal: no CommandSpec is registered in ops/commands.py',
    ],
    "abe": [
        "abe: preset key 'correction_mode' is in the ToolSpec but not in the CommandSpec",
        "abe: preset key 'manual_points' is in the ToolSpec but not in the CommandSpec",
        'abe.rbf_smooth: max differs (tool None, command 1000.0)',
    ],
    "background_neutral": [
        "background_neutral.rect_norm: default differs (tool 'none', command None)",
    ],
    "white_balance": [
        'white_balance.threshold: min differs (tool 0.5, command 1.0)',
        'white_balance.threshold: max differs (tool None, command 200.0)',
        'white_balance.r_gain: min differs (tool 0.0, command 0.5)',
        'white_balance.r_gain: max differs (tool None, command 2.0)',
        'white_balance.g_gain: min differs (tool 0.0, command 0.5)',
        'white_balance.g_gain: max differs (tool None, command 2.0)',
        'white_balance.b_gain: min differs (tool 0.0, command 0.5)',
        'white_balance.b_gain: max differs (tool None, command 2.0)',
    ],
    "remove_green": [
        "remove_green: preset key 'channel' is in the ToolSpec but not in the CommandSpec",
    ],
    "rgb_align": [
        'rgb_align: no CommandSpec is registered in ops/commands.py',
    ],
    "satchroma": [
        'satchroma: no CommandSpec is registered in ops/commands.py',
    ],
    "clahe": [
        'clahe: no CommandSpec is registered in ops/commands.py',
    ],
    "texture_clarity": [
        'texture_clarity: no CommandSpec is registered in ops/commands.py',
    ],
    "morphology": [],
    "wavescale_hdr": [],
    "wavescale_dark_enhance": [],
    "banding_blaster": [],
}


def test_the_table_lists_exactly_the_migrated_tools():
    assert sorted(KNOWN_DIFFERENCES) == sorted(tool_cores.TOOL_MODULES)


@pytest.mark.parametrize("tool", sorted(KNOWN_DIFFERENCES))
def test_spec_matches_command_table(tool):
    found = compare_with_command_spec(TOOLS[tool])
    new = [d for d in found if d not in KNOWN_DIFFERENCES[tool]]
    resolved = [d for d in KNOWN_DIFFERENCES[tool] if d not in found]
    assert not new, f"{tool}: ToolSpec and ops/commands.py now disagree in a new way: {new}"
    assert not resolved, f"{tool}: resolved, remove from KNOWN_DIFFERENCES: {resolved}"
