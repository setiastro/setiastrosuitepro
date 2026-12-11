# tests/tool_layer/test_lazy_tool_cores.py
"""
The command line must start fast: importing process_cli registers every tool from its
light declaration (tool_specs/<tool>.py) and imports no core (numpy/cv2/numba helpers).
A core is imported the first time one of its spec's functions is used.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

SRC = str(Path(__file__).resolve().parents[2] / "src")
CORES = Path(SRC, "setiastro", "saspro", "tool_cores")


def _run(code: str) -> str:
    env = dict(os.environ, PYTHONPATH=SRC, QT_QPA_PLATFORM="offscreen")
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_importing_process_cli_loads_no_core_and_no_heavy_module():
    out = _run(
        "import sys\n"
        "import setiastro.saspro.process_cli as pc\n"
        "from setiastro.saspro.ops.tool_registry import TOOLS\n"
        "assert pc.TOOLS is TOOLS and len(TOOLS) >= 18   # migrated and legacy entries, one table\n"
        "cores = sorted(m for m in sys.modules if m.startswith('setiastro.saspro.tool_cores.'))\n"
        "heavy = [m for m in ('cv2', 'numba', 'scipy', 'PyQt6') if m in sys.modules]\n"
        "print('CORES', cores); print('HEAVY', heavy)\n"
    )
    assert "CORES []" in out, out
    assert "HEAVY []" in out, out


def _first_tool():
    sys.path.insert(0, SRC)
    from setiastro.saspro import tool_cores
    if not tool_cores.TOOL_MODULES:
        pytest.skip("no tool has been migrated yet")
    return tool_cores.TOOL_MODULES[0]


def test_accessing_core_imports_just_that_tool():
    tool = _first_tool()
    out = _run(
        "import sys\n"
        "from setiastro.saspro import process_cli\n"
        "from setiastro.saspro.ops.tool_registry import TOOLS\n"
        f"spec = TOOLS[{tool!r}]\n"
        "assert spec.migrated and spec.params\n"
        "pre = 'setiastro.saspro.tool_cores.'\n"
        "assert not [m for m in sys.modules if m.startswith(pre)]\n"
        "spec.core.resolve_params\n"
        "print('CORES', sorted(m[len(pre):] for m in sys.modules if m.startswith(pre)))\n"
        f"import setiastro.saspro.tool_cores.{tool} as m\n"
        f"assert TOOLS[{tool!r}] is spec and m.SPEC is spec and spec.core is m.core\n"
        "assert spec.run is not None and spec.step_name is m.step_name\n"
    )
    assert f"CORES ['{tool}']" in out, out


def test_every_core_is_declared_and_declarations_match_the_loaded_spec():
    out = _run(
        "import importlib, json\n"
        "from setiastro.saspro import tool_cores\n"
        "from setiastro.saspro.ops.tool_registry import TOOLS, LazyAttr\n"
        "def snap(s):\n"
        "    return dict(name=s.name, summary=s.summary, notes=s.notes, mask=s.mask, aliases=list(s.aliases),\n"
        "        honors=s.honors_mask, stars=s.needs_stars, params=[repr(p) for p in s.params],\n"
        "        hooks=[h for h in ('core','step_name','describe','log_line','edit_metadata','run') if getattr(s, h) is not None])\n"
        "order = list(TOOLS)\n"
        "before = {k: snap(s) for k, s in TOOLS.items()}\n"
        "for k in tool_cores.TOOL_MODULES:\n"
        "    importlib.import_module('setiastro.saspro.tool_cores.' + k)\n"
        "assert list(TOOLS) == order\n"
        "for k, s in TOOLS.items():\n"
        "    assert snap(s) == before[k], k\n"
        "    if k not in tool_cores.TOOL_MODULES:\n"
        "        continue   # a tool not migrated yet keeps its hand-written entry\n"
        "    for h in ('core','step_name','describe','log_line','edit_metadata','run'):\n"
        "        assert not isinstance(getattr(s, h), LazyAttr), (k, h)\n"
        "print('OK', len(TOOLS))\n"
    )
    assert out.startswith("OK"), out
    on_disk = {p.stem for p in CORES.glob("*.py") if not p.name.startswith("_")}
    from setiastro.saspro import tool_cores
    assert on_disk == set(tool_cores.TOOL_MODULES)