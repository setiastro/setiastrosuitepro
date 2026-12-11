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

from typing import Any

from setiastro.saspro.ops.commands import CommandSpec, PresetSpec
from setiastro.saspro.ops.tool_registry import Param, ToolSpec

__all__ = ["preset_spec_for", "command_spec_for", "compare_with_command_spec"]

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
