# tests/characterization/test_apply_contract.py
"""
What happens when a tool runs on a live document (the in-app path, as opposed
to the command line): one undoable step, undo restores the image exactly, and
the pixels equal what the command line produced. The planned ApplyResult
service has to keep all three.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

import _support
from _cases import all_cases
from conftest import GOLDEN_DIR

IDS = [f"{t}:{n}" for t, n, _ in all_cases()]


@pytest.fixture(scope="module")
def qapp_and_dm():
    from setiastro.saspro import process_cli
    app = process_cli._ensure_app()
    return app, process_cli._RunContext.doc_manager()


@pytest.fixture(scope="module")
def stored():
    return json.loads((GOLDEN_DIR / "process_tools.json").read_text())


@pytest.mark.parametrize("tool,name,preset", all_cases(), ids=IDS)
def test_live_document_apply(qapp_and_dm, stored, sample_fits, tool, name, preset):
    from setiastro.saspro import process_cli
    _, dm = qapp_and_dm
    source = process_cli.load_document(str(sample_fits)).image
    doc = dm.open_array(source.copy(), {}, f"char-{tool}-{name}")
    before = np.array(doc.image, copy=True)
    depth0 = len(doc.get_undo_stack())

    t = process_cli.TOOLS[tool]
    ctx = process_cli._RunContext(doc, quiet=True)
    np.random.seed(0)
    full = process_cli.build_preset(t, preset, {p.key: None for p in t.params})
    t.run(doc, full, ctx)

    changed = not np.array_equal(doc.image, before)
    depth = len(doc.get_undo_stack()) - depth0
    assert depth <= 1, f"{tool} pushed {depth} undo steps for one run"
    if changed:
        assert depth == 1, f"{tool} changed the image without an undo step"
        assert doc.can_undo()
    expected = stored.get(f"{tool}:{name}")
    if expected is not None:
        chw = np.moveaxis(doc.image, -1, 0) if doc.image.ndim == 3 else doc.image   # FITS stores channels first
        _support.assert_matches(_support.fingerprint(chw), expected, where=f"{tool}:{name}")
    if changed:
        assert doc.undo()
        assert np.array_equal(doc.image, before), f"{tool}: undo did not restore the image"
        assert doc.can_redo()
        assert doc.redo()
        assert not np.array_equal(doc.image, before)


# ── what ApplyResult will own: step names, edit metadata, masks ─────────────

def _fresh_doc(dm, sample_fits, label):
    from setiastro.saspro import process_cli
    return dm.open_array(process_cli.load_document(str(sample_fits)).image.copy(), {}, label)


@pytest.mark.parametrize("tool,name,preset", all_cases(), ids=IDS)
def test_step_name_and_metadata(golden, qapp_and_dm, sample_fits, tool, name, preset):
    from setiastro.saspro import process_cli
    _, dm = qapp_and_dm
    doc = _fresh_doc(dm, sample_fits, f"names-{tool}-{name}")
    t = process_cli.TOOLS[tool]
    ctx = process_cli._RunContext(doc, quiet=True)
    np.random.seed(0)
    t.run(doc, process_cli.build_preset(t, preset, {p.key: None for p in t.params}), ctx)
    meta = doc.metadata or {}
    golden.check(f"{tool}:{name}", {
        "last_undo_name": doc.last_undo_name(),
        "step_name": meta.get("step_name"),
        "command_id": meta.get("command_id"),
        "dirty": bool(doc.dirty),
        "extra_docs": len(ctx.extra_docs),
    })


MASK_TOOLS = ["stat_stretch", "star_stretch", "levels", "curves", "pedestal", "satchroma",
              "remove_green", "clahe", "texture_clarity", "morphology", "halo_b_gon",
              "banding_blaster", "abe", "background_neutral"]


@pytest.mark.parametrize("tool", MASK_TOOLS)
def test_active_mask_result(golden, qapp_and_dm, sample_fits, tool):
    """The result with an active mask: left half affected, right half protected."""
    from setiastro.saspro import process_cli
    from setiastro.saspro.masks_core import MaskLayer
    _, dm = qapp_and_dm
    doc = _fresh_doc(dm, sample_fits, f"mask-{tool}")
    h, w = doc.image.shape[:2]
    m = np.zeros((h, w), np.float32)
    m[:, : w // 2] = 1.0
    doc.masks["m1"] = MaskLayer(id="m1", name="half", data=m)
    doc.active_mask_id = "m1"
    t = process_cli.TOOLS[tool]
    ctx = process_cli._RunContext(doc, quiet=True)
    np.random.seed(0)
    t.run(doc, process_cli.build_preset(t, {}, {p.key: None for p in t.params}), ctx)
    chw = np.moveaxis(doc.image, -1, 0) if doc.image.ndim == 3 else doc.image
    golden.check(f"mask:{tool}", _support.fingerprint(chw))
