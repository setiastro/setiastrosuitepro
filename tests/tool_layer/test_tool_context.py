# tests/tool_layer/test_tool_context.py
"""ToolContext, ToolFailed, context_from_legacy, and their lazy re-export from the registry."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from setiastro.saspro.ops import tool_context as tc

SRC = str(Path(__file__).resolve().parents[2] / "src")


def test_defaults_are_inert_and_not_shared():
    a, b = tc.ToolContext(), tc.ToolContext()
    assert a.log("x") is None and a.warn("x") is None and a.progress(1, 2) is True
    assert a.is_mono is False
    a.settings["k"] = 1
    a.info["k"] = 1
    assert b.settings == {} and b.info == {}


def test_tool_failed_is_a_runtime_error():
    assert issubclass(tc.ToolFailed, RuntimeError)


def test_context_from_legacy_wraps_log_and_warn():
    got = []

    class Legacy:
        log = staticmethod(lambda m: got.append(("log", m)))
        warn = staticmethod(lambda m: got.append(("warn", m)))

    t = tc.context_from_legacy(Legacy(), is_mono=True)
    t.log("a")
    t.warn("b")
    assert got == [("log", "a"), ("warn", "b")] and t.is_mono is True
    bare = tc.context_from_legacy(object())
    assert bare.log("x") is None and bare.warn("x") is None


def test_registry_reexports_lazily_without_importing_numpy_or_qt():
    code = (
        "import sys\n"
        "import setiastro.saspro.ops.tool_registry as r\n"
        "assert 'setiastro.saspro.ops.tool_context' not in sys.modules\n"
        "assert not any(m == 'numpy' or m.startswith('PyQt') for m in sys.modules)\n"
        "from setiastro.saspro.ops.tool_registry import ToolContext, ToolFailed, context_from_legacy\n"
        "from setiastro.saspro.ops import tool_context as t\n"
        "assert ToolContext is t.ToolContext and ToolFailed is t.ToolFailed\n"
        "assert 'numpy' not in sys.modules\n"
        "try:\n    r.nope\nexcept AttributeError: pass\nelse: raise SystemExit('no AttributeError')\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": SRC})
    assert r.returncode == 0, r.stderr[-600:]
