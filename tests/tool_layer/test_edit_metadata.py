# tests/tool_layer/test_edit_metadata.py
"""The one way to add edit metadata and relabel the undo step (see MIGRATION.md)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from setiastro.saspro.ops.apply_result import apply_result  # noqa: E402
from setiastro.saspro.ops.tool_registry import ToolContext, ToolSpec  # noqa: E402


class _Doc:
    def __init__(self):
        self.image = np.zeros((4, 4, 3), np.float32)
        self.calls = []

    def apply_edit(self, arr, metadata=None, step_name=None):
        self.calls.append((metadata, step_name))


def _spec(**kw):
    return ToolSpec(id="t", name="T", summary="", core=lambda i, p, tc: i,
                    step_name=lambda p, m: "T label", **kw)


def test_standard_keys_and_default_label():
    doc = _Doc()
    apply_result(doc, np.ones((4, 4, 3), np.float32), spec=_spec(), params={"a": 1})
    meta, step = doc.calls[0]
    assert meta == {"step_name": "T label", "command_id": "t", "preset": {"a": 1}}
    assert step == "T label"


def test_info_then_hook_merge_and_undo_override():
    doc = _Doc()
    spec = _spec(edit_metadata=lambda p, masked, out, tc: {"b": masked, "x": "hook"})
    tc = ToolContext(info={"edit_metadata": {"a": 1, "x": "info"}, "undo_name": "Other"})
    apply_result(doc, np.ones((4, 4, 3), np.float32), spec=spec, params={}, tc=tc, masked=True)
    meta, step = doc.calls[0]
    assert meta["a"] == 1 and meta["b"] is True and meta["x"] == "hook"
    assert {"step_name", "command_id", "preset"} <= set(meta)
    assert meta["step_name"] == "T label"      # only the undo label is overridden
    assert step == "Other"


def test_exact_metadata_replaces_everything():
    """ABE's dialog Apply: its own keys, no command_id/preset, tool hook ignored."""
    doc = _Doc()
    spec = _spec(edit_metadata=lambda p, masked, out, tc: {"hook": True})
    apply_result(doc, np.ones((4, 4, 3), np.float32), spec=spec, params={"a": 1},
                 tc=ToolContext(info={"undo_name": "ABE (deg=2)", "edit_metadata": {"n": 1}}),
                 metadata={"step_name": "ABE", "abe": {"degree": 2}})
    meta, step = doc.calls[0]
    assert meta == {"step_name": "ABE", "abe": {"degree": 2}}
    assert step == "ABE (deg=2)"


def test_abe_dialog_apply_imports_resolve():
    """_finish_apply imports these at run time; a rename would only fail in the GUI."""
    from setiastro.saspro.tool_cores.abe import SPEC
    assert SPEC.id == "abe" and SPEC.migrated
