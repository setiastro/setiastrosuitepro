# tests/tool_layer/test_registry.py
"""
The tool registry: register / resolve / aliases, lazy declare + bind, and that it
imports without Qt. Only fake tools are used; no real tool is registered yet.
"""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from setiastro.saspro.ops import tool_registry as tr
from setiastro.saspro.ops.tool_registry import (
    OTHER_TOOLS, TOOLS, CliSpec, LazyAttr, Param, ToolSpec, declare, register, resolve,
)

SRC = str(Path(__file__).resolve().parents[2] / "src")


@pytest.fixture(autouse=True)
def clean_registry():
    saved = (dict(TOOLS), dict(OTHER_TOOLS), dict(tr._ALIASES))
    yield
    for table, old in zip((TOOLS, OTHER_TOOLS, tr._ALIASES), saved):
        table.clear()
        table.update(old)


def _noop(doc, preset, ctx):
    return None


def _fake(id="fake_tool", **kw):
    return ToolSpec(id, "Fake Tool", "A fake.", run=_noop, **kw)


def test_register_and_resolve_by_id_and_aliases():
    spec = register(_fake(aliases=["Fake-Alias", "ft"]))
    assert TOOLS["fake_tool"] is spec
    for name in ("fake_tool", "FAKE_TOOL", "fake-tool", " ft ", "fake_alias", "Fake-Alias"):
        assert resolve(name) is spec, name
    assert resolve("nope") is None
    assert resolve("") is None and resolve(None) is None


def test_non_pixel_tools_go_to_other_tools_and_do_not_resolve():
    spec = register(ToolSpec("file_tool", "F", "f", kind="file", cli=CliSpec(command="ft")))
    assert OTHER_TOOLS["file_tool"] is spec
    assert "file_tool" not in TOOLS
    assert resolve("file_tool") is None


def test_pixel_tool_needs_something_to_run():
    with pytest.raises(ValueError):
        ToolSpec("empty", "E", "e")


def test_registering_the_same_id_again_replaces_it_and_drops_its_old_aliases():
    first = register(_fake(aliases=["old_alias"]))
    second = register(_fake(aliases=["new_alias"]))
    assert TOOLS["fake_tool"] is second and first is not second
    assert resolve("new_alias") is second
    assert resolve("old_alias") is None
    assert resolve("fake_tool") is second


def test_aliases_are_stripped_and_lowercased_at_registration():
    spec = register(_fake(aliases=["  Mixed-Case  ", ""]))
    assert tr._ALIASES["mixed_case"] == "fake_tool"
    assert "" not in tr._ALIASES
    assert resolve("MIXED_case") is spec


def test_alias_equal_to_another_tools_id_is_refused():
    a = register(_fake("tool_a"))
    with pytest.raises(ValueError):
        register(_fake("tool_b", aliases=["Tool-A"]))
    assert resolve("tool_a") is a and "tool_b" not in TOOLS


def test_alias_owned_by_another_tool_is_refused_and_nothing_changes():
    a = register(_fake("tool_a", aliases=["shared"]))
    with pytest.raises(ValueError):
        register(_fake("tool_b", aliases=["fresh", "shared"]))
    assert resolve("shared") is a and resolve("fresh") is None and "tool_b" not in TOOLS


def test_an_id_equal_to_another_tools_alias_is_refused():
    register(_fake("tool_a", aliases=["taken"]))
    with pytest.raises(ValueError):
        register(_fake("taken"))


def test_unknown_kind_is_refused():
    with pytest.raises(ValueError):
        ToolSpec("typo", "T", "t", kind="pixel", run=_noop)
    assert "typo" not in OTHER_TOOLS


def test_core_without_apply_result_gives_a_clear_error(monkeypatch):
    # Simulate ops.apply_result being absent (it is added by a later PR of the series, so
    # this test must hold whether or not the module exists in the tree it runs in).
    import sys
    monkeypatch.setitem(sys.modules, "setiastro.saspro.ops.apply_result", None)
    spec = register(ToolSpec("core_only", "C", "c", core=lambda image, params, tc: image))
    with pytest.raises(RuntimeError, match="apply_result"):
        spec.run(None, {}, None)


def test_resolve_only_swallows_import_errors(monkeypatch):
    import setiastro.saspro.command_ids as ci
    register(_fake())
    def boom(name):
        raise ValueError("bug")
    monkeypatch.setattr(ci, "normalize_command_id", boom)
    with pytest.raises(ValueError):
        resolve("something else")


def test_params_defaults_and_option_names():
    spec = _fake(params=[
        Param("amount", "float", 0.5, "Strength", min=0, max=1),
        Param("mode", "choice", "a", "Mode", choices=["a", "b"], flag="--how"),
    ])
    assert spec.defaults() == {"amount": 0.5, "mode": "a"}
    assert [p.option for p in spec.params] == ["--amount", "--how"]
    assert Param("big_one", "int", 1, "").option == "--big-one"
    assert not spec.migrated


def test_tool_alias_is_toolspec():
    assert tr.Tool is ToolSpec


@pytest.fixture
def dummy_module(tmp_path, monkeypatch):
    """A tiny heavy module that binds itself to its spec, like tool_cores/<tool>.py will."""
    name = "dummy_core_for_registry_test"
    (tmp_path / f"{name}.py").write_text(textwrap.dedent("""
        from setiastro.saspro.ops.tool_registry import TOOLS
        LOADED = True
        def core(image, params, tc):
            return ("core", image, params, tc)
        def step_name(params, masked):
            return "Dummy step"
        def resolve_params(preset):
            return dict(preset)
        TOOLS["dummy_lazy"].bind(core=core, step_name=step_name)
    """))
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop(name, None)
    yield name
    sys.modules.pop(name, None)


def test_declare_does_not_import_the_module_until_first_use(dummy_module):
    spec = declare("dummy_lazy", "Dummy", "Lazy.", module=dummy_module,
                   hooks=("core", "step_name"), params=[Param("x", "int", 1, "x")])
    assert dummy_module not in sys.modules
    assert TOOLS["dummy_lazy"] is spec and resolve("dummy_lazy") is spec
    assert isinstance(spec.core, LazyAttr) and spec.migrated
    assert "lazy" in repr(spec.core) and dummy_module in repr(spec.core)
    assert spec.defaults() == {"x": 1}
    assert dummy_module not in sys.modules          # reading metadata is still free

    assert spec.step_name({}, False) == "Dummy step"   # first call imports it
    assert dummy_module in sys.modules
    # the module bound the real functions over the proxies
    assert not isinstance(spec.core, LazyAttr)
    assert spec.core(1, {}, None) == ("core", 1, {}, None)


def test_lazy_attribute_lookup_imports_and_forwards(dummy_module):
    declare("dummy_lazy", "Dummy", "Lazy.", module=dummy_module, hooks=("core",))
    assert dummy_module not in sys.modules
    # a proxy forwards attribute access to the real function, importing the module
    assert LazyAttr(dummy_module, "resolve_params")({"a": 1}) == {"a": 1}
    assert dummy_module in sys.modules

def test_lazy_attribute_dunder_lookup_does_not_import(dummy_module):
    declare("dummy_lazy", "Dummy", "Lazy.", module=dummy_module, hooks=("core",))
    with pytest.raises(AttributeError):
        TOOLS["dummy_lazy"].core.__wrapped__
    assert dummy_module not in sys.modules      # the dunder guard answers without importing


def test_lazy_attribute_dunder_guard_hides_a_wrapped_target(tmp_path, monkeypatch):
    name = "dummy_wrapped_for_registry_test"
    (tmp_path / f"{name}.py").write_text("def f():\n    pass\nf.__wrapped__ = f\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        with pytest.raises(AttributeError):
            LazyAttr(name, "f").__wrapped__
    finally:
        sys.modules.pop(name, None)


def test_declare_with_legacy_run_hook(dummy_module):
    spec = declare("dummy_lazy", "Dummy", "Lazy.", module=dummy_module, hooks=(), run="core")
    assert isinstance(spec.run, LazyAttr) and not spec.migrated


def test_bind_ignores_none_and_sets_the_rest():
    spec = register(_fake())
    spec.step_name = len          # sentinel: bind(None) must leave it alone
    spec.bind(step_name=None, describe=str)
    assert spec.step_name is len and spec.describe is str


def test_registry_imports_without_qt_or_heavy_modules():
    code = textwrap.dedent("""
        import sys

        class Block:
            def find_spec(self, name, path=None, target=None):
                if name.split('.')[0] in ('PyQt6', 'PyQt5', 'PySide6', 'numpy', 'cv2', 'scipy'):
                    raise ImportError('blocked: ' + name)

        sys.meta_path.insert(0, Block())
        import setiastro.saspro.ops.tool_registry as tr
        tr.register(tr.ToolSpec('t', 'T', 't', run=lambda d, p, c: None))
        assert tr.resolve('t') is not None
        assert tr.resolve('unknown_tool') is None     # resolve's command-id fallback must not need Qt
        bad = [m for m in sys.modules if m.split('.')[0] in ('PyQt6', 'numpy', 'cv2', 'scipy')]
        assert not bad, bad
        assert 'setiastro.saspro.ops.tool_context' not in sys.modules
        print('OK')
    """)
    env = dict(os.environ, PYTHONPATH=SRC, QT_QPA_PLATFORM="offscreen")
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert "OK" in r.stdout
