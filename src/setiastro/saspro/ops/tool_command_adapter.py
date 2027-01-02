# src/setiastro/saspro/ops/tool_command_adapter.py
"""
Ties the tool registry (ops/tool_registry.py) to the older command table
(ops/commands.py: CommandSpec / PresetSpec / COMMAND_REGISTRY).

A tool must not be described in two places that can disagree. For a tool that
has a ToolSpec, the ToolSpec is the description; this module can

  * build the CommandSpec from it              -> command_spec_for(tool_spec)
  * list where an existing CommandSpec differs -> compare_with_command_spec(tool_spec)

Not compared: aliases, examples, group, ui_method, headless_method, import_path,
replay_apply_name, and prose (name, title, notes, summary, descriptions).
command_spec_for(...) is therefore NOT a drop-in replacement for a hand-written
CommandSpec: it leaves those fields at their defaults or fills only some of them.

The tool-layer tests call compare_with_command_spec for every registered tool
and require an empty list. No Qt, no numpy: both modules are plain dataclasses.
"""
from __future__ import annotations

import re
from dataclasses import replace
from typing import Any

from setiastro.saspro.ops.commands import CommandSpec, PresetSpec
from setiastro.saspro.ops.tool_registry import Param, ToolSpec

__all__ = ["preset_spec_for", "command_spec_for", "compare_with_command_spec",
           "as_setting_names", "script_spec_for"]

# Param.type -> PresetSpec.type (the other types have the same name in both).
_TYPE_TO_PRESET = {"choice": "enum", "json": "dict"}

_MODE_FLAGS = ("supports_mono", "supports_rgb", "supports_linear", "supports_nonlinear")


def _preset_type(param_type: str) -> str:
    return _TYPE_TO_PRESET.get(param_type, param_type)


def preset_spec_for(param: Param) -> PresetSpec:
    """The PresetSpec that describes one Param."""
    return PresetSpec(
        key=param.key,
        type=_preset_type(param.type),
        default=param.default,
        min=param.min,
        max=param.max,
        enum=list(param.choices) if param.choices else None,
        desc=param.help,
    )


def command_spec_for(tool_spec: ToolSpec) -> CommandSpec:
    """
    Build a CommandSpec from a ToolSpec: id, title, summary, aliases, examples,
    the supported image modes and one PresetSpec per preset Param (CLI-only
    options with `in_preset=False` are not part of the preset and are left out).
    """
    return CommandSpec(
        id=tool_spec.id,
        name=tool_spec.name,
        title=tool_spec.name,
        notes=tool_spec.summary,
        summary=tool_spec.summary,
        presets=[preset_spec_for(p) for p in tool_spec.params if p.in_preset],
        examples=list(tool_spec.examples),
        aliases=list(tool_spec.aliases),
        **{flag: bool(getattr(tool_spec, flag)) for flag in _MODE_FLAGS},
    )


def as_setting_names(text: str) -> str:
    """Text written for the command line, with its options as settings: --tile-px -> tile_px."""
    return re.sub(r"--([a-z][a-z-]*)", lambda m: m.group(1).replace("-", "_"), text or "")


# The tools the command table (ops/commands.py) doesn't list: where the script
# help shows them, and settings that make a useful example.
_SCRIPT_HELP = {
    "clahe": ("Contrast", {"clip_limit": 2.0, "tile_px": 128, "blend": 0.5}),
    "freqsep": ("Contrast", {"radius": 6.0, "detail": 1.4, "denoise": 0.3}),
    "levels": ("Stretch", {"black": 0.02, "mid": 0.4, "white": 1.0}),
    "pedestal": ("Background", {"mode": "percentile", "percentile": 0.1}),
    "rgb_align": ("Color", {"model": "edge", "sep_sigma": 3.0}),
    "satchroma": ("Color", {"mode": "saturation", "points": [[0.0, 1.3], [1.0, 1.3]]}),
    "texture_clarity": ("Contrast", {"t_amt": 0.3, "c_amt": 0.2}),
}


def script_spec_for(tool_spec: ToolSpec) -> CommandSpec:
    """The CommandSpec of a tool only the registry describes, for ctx.run_command and its help."""
    spec = command_spec_for(tool_spec)
    for ps in spec.presets:
        ps.desc = as_setting_names(ps.desc)
    group, example = _SCRIPT_HELP.get(tool_spec.id, ("General", {}))
    notes = (spec.notes[:1].upper() + spec.notes[1:] + " " + (tool_spec.notes or "")).strip()
    return replace(spec, group=group, notes=notes, summary=notes,
                   examples=[f"ctx.run_command({tool_spec.id!r}, {example!r})"])


def _same(a: Any, b: Any) -> bool:
    # bool is not a number here (True != 1), and NaN equals NaN.
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    if isinstance(a, float) and isinstance(b, float) and a != a and b != b:
        return True
    try:
        return bool(a == b)
    except Exception:
        return False


def compare_with_command_spec(tool_spec: ToolSpec, command_spec: CommandSpec | None = None) -> list[str]:
    """
    Human-readable disagreements between a ToolSpec and a CommandSpec; an empty
    list means they agree. `command_spec` defaults to the one ops/commands.py
    registers for the tool's id (its aliases included). Prose (name, notes) is
    not compared, nor are aliases, examples and the other fields listed in the module
    docstring; ids, supported modes, preset keys, types, defaults, choices
    and limits are.
    """
    tid = tool_spec.id
    if command_spec is None:
        from setiastro.saspro.ops.commands import get_spec
        command_spec = get_spec(tid)
        if command_spec is None:
            return [f"{tid}: no CommandSpec is registered in ops/commands.py"]

    out: list[str] = []
    if command_spec.id != tid:
        out.append(f"{tid}: id differs (tool {tid!r}, command {command_spec.id!r})")

    for flag in _MODE_FLAGS:
        t, c = bool(getattr(tool_spec, flag)), bool(getattr(command_spec, flag))
        if t != c:
            out.append(f"{tid}: {flag} differs (tool {t}, command {c})")

    tool_params = {p.key: p for p in tool_spec.params if p.in_preset}
    cmd_presets = {p.key: p for p in command_spec.presets}
    for key in tool_params:
        if key not in cmd_presets:
            out.append(f"{tid}: preset key {key!r} is in the ToolSpec but not in the CommandSpec")
    for key in cmd_presets:
        if key not in tool_params:
            out.append(f"{tid}: preset key {key!r} is in the CommandSpec but not in the ToolSpec")

    for key, p in tool_params.items():
        c = cmd_presets.get(key)
        if c is None:
            continue
        want = _preset_type(p.type)
        if c.type != want:
            out.append(f"{tid}.{key}: type differs (tool {want!r}, command {c.type!r})")
        if not _same(p.default, c.default):
            out.append(f"{tid}.{key}: default differs (tool {p.default!r}, command {c.default!r})")
        t_choices = list(p.choices) if p.choices else None
        c_choices = list(c.enum) if c.enum else None
        if t_choices != c_choices:
            out.append(f"{tid}.{key}: choices differ (tool {t_choices!r}, command {c_choices!r})")
        if not _same(p.min, c.min):
            out.append(f"{tid}.{key}: min differs (tool {p.min!r}, command {c.min!r})")
        if not _same(p.max, c.max):
            out.append(f"{tid}.{key}: max differs (tool {p.max!r}, command {c.max!r})")
    return out
