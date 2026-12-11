# tests/tool_layer/test_tool_command_adapter.py
"""
The adapter between the tool registry and ops/commands.py. Fake specs only.
"""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from dataclasses import replace
from pathlib import Path


from setiastro.saspro.ops import commands
from setiastro.saspro.ops.commands import CommandSpec, PresetSpec
from setiastro.saspro.ops.tool_command_adapter import (
    _same, command_spec_for, compare_with_command_spec, preset_spec_for,
)
from setiastro.saspro.ops.tool_registry import Param, ToolSpec

SRC = str(Path(__file__).resolve().parents[2] / "src")


def _tool(**kw) -> ToolSpec:
    return ToolSpec(
        "fake_tool", "Fake Tool", "Does fake things.", run=lambda d, p, c: None,
        params=[
            Param("amount", "float", 0.5, "Strength", min=0.0, max=1.0),
            Param("steps", "int", 3, "Steps", min=1, max=10),
            Param("linked", "bool", True, "Link channels"),
            Param("mode", "choice", "fast", "Mode", choices=["fast", "slow"]),
            Param("label", "str", "", "Label"),
            Param("curve", "json", None, "Curve points"),
            Param("input", "str", "", "Input path", in_preset=False),
        ],
        aliases=["ft"], examples=["fake_tool amount=0.2"], **kw,
    )


def test_command_spec_for_carries_the_tool_description():
    tool = _tool(supports_nonlinear=False)
    cs = command_spec_for(tool)
    assert isinstance(cs, CommandSpec)
    assert (cs.id, cs.name, cs.title) == ("fake_tool", "Fake Tool", "Fake Tool")
    assert cs.notes == cs.summary == "Does fake things."
    assert cs.aliases == ["ft"] and cs.examples == ["fake_tool amount=0.2"]
    assert (cs.supports_mono, cs.supports_rgb, cs.supports_linear, cs.supports_nonlinear) == (True, True, True, False)
    by_key = {p.key: p for p in cs.presets}
    assert list(by_key) == ["amount", "steps", "linked", "mode", "label", "curve"]   # CLI-only "input" left out
    assert (by_key["amount"].type, by_key["amount"].default, by_key["amount"].min, by_key["amount"].max) == ("float", 0.5, 0.0, 1.0)
    assert by_key["mode"].type == "enum" and by_key["mode"].enum == ["fast", "slow"]
    assert by_key["curve"].type == "dict"
    assert by_key["amount"].desc == "Strength"


def test_round_trip_agrees():
    tool = _tool()
    assert compare_with_command_spec(tool, command_spec_for(tool)) == []


def test_preset_spec_for_does_not_share_the_choices_list():
    p = Param("mode", "choice", "a", "", choices=["a", "b"])
    ps = preset_spec_for(p)
    ps.enum.append("c")
    assert p.choices == ["a", "b"]


def test_deliberate_disagreements_are_all_reported():
    tool = _tool()
    cs = command_spec_for(tool)
    cs.id = "other_id"
    cs.supports_mono = False
    by = {p.key: p for p in cs.presets}
    by["amount"].default = 0.9
    by["amount"].max = 2.0
    by["steps"].min = 0
    by["mode"].enum = ["fast", "medium"]
    by["linked"].type = "str"
    cs.presets = [p for p in cs.presets if p.key != "label"]
    cs.presets.append(PresetSpec("extra", "int", 1))

    msgs = compare_with_command_spec(tool, cs)
    text = "\n".join(msgs)
    for needle in (
        "id differs", "supports_mono differs",
        "amount: default differs", "amount: max differs", "steps: min differs",
        "mode: choices differ", "linked: type differs",
        "preset key 'label' is in the ToolSpec but not in the CommandSpec",
        "preset key 'extra' is in the CommandSpec but not in the ToolSpec",
    ):
        assert needle in text, (needle, text)
    assert len(msgs) == 9, msgs
    assert all(isinstance(m, str) and m.startswith("fake_tool") for m in msgs)


def test_compare_looks_up_the_registered_command_spec(monkeypatch):
    tool = _tool()
    assert "no CommandSpec is registered" in compare_with_command_spec(tool)[0]

    monkeypatch.setitem(commands.COMMAND_REGISTRY, "fake_tool", command_spec_for(tool))
    assert compare_with_command_spec(tool) == []

    changed = replace(tool, supports_rgb=False)
    assert compare_with_command_spec(changed) == ["fake_tool: supports_rgb differs (tool False, command True)"]


def test_adapter_imports_without_qt_and_does_not_change_commands_import():
    code = textwrap.dedent("""
        import sys

        class Block:
            def find_spec(self, name, path=None, target=None):
                if name.split('.')[0] in ('PyQt6', 'PyQt5', 'PySide6', 'numpy', 'cv2', 'scipy'):
                    raise ImportError('blocked: ' + name)

        sys.meta_path.insert(0, Block())
        from setiastro.saspro.ops.tool_registry import ToolSpec, Param
        from setiastro.saspro.ops.tool_command_adapter import command_spec_for, compare_with_command_spec
        t = ToolSpec('t', 'T', 's', run=lambda d, p, c: None, params=[Param('a', 'int', 1, 'a')])
        assert compare_with_command_spec(t, command_spec_for(t)) == []
        assert compare_with_command_spec(t)      # no CommandSpec for 't': reported, not raised
        print('OK')
    """)
    env = dict(os.environ, PYTHONPATH=SRC, QT_QPA_PLATFORM="offscreen")
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert "OK" in r.stdout


# TEMPORARY: a later PR of this series deletes this test once the app uses the registry.
def test_nothing_in_the_app_imports_the_new_modules_yet():
    code = ("import sys, setiastro.saspro.process_cli\n"
            "bad=[m for m in sys.modules if m.endswith(('ops.tool_registry','ops.tool_command_adapter'))]\n"
            "print('BAD', bad)\n")
    env = dict(os.environ, PYTHONPATH=SRC, QT_QPA_PLATFORM="offscreen")
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert "BAD []" in r.stdout


def test_same_compares_bool_and_numbers_strictly_and_nan_equal():
    assert not _same(1, True) and not _same(True, 1) and not _same(0.0, False)
    assert _same(True, True) and _same(1, 1.0)
    nan = float("nan")
    assert _same(nan, float("nan"))
    assert not _same(nan, 1.0)


def test_compare_reports_bool_vs_int_default_and_accepts_nan_default():
    tool = ToolSpec("t", "T", "s", run=lambda d, p, c: None,
                    params=[Param("a", "bool", True, "a"), Param("b", "float", float("nan"), "b")])
    cs = command_spec_for(tool)
    assert compare_with_command_spec(tool, cs) == []
    cs.presets[0].default = 1
    msgs = compare_with_command_spec(tool, cs)
    assert len(msgs) == 1 and "a: default differs" in msgs[0]
