# tests/tool_layer/test_apply_result.py
"""apply_result / run_core_on_document with a fake spec and a stub document."""
from __future__ import annotations

import numpy as np
import pytest

from setiastro.saspro.ops.apply_result import (
    active_mask_array, apply_result, blend_with_mask_array, run_core_on_document, source_float,
)
from setiastro.saspro.ops.tool_context import ToolContext, ToolFailed
from setiastro.saspro.ops.tool_registry import ToolSpec


class _Mask:
    def __init__(self, data, opacity=1.0):
        self.data = data
        self.opacity = opacity


class _Doc:
    def __init__(self, shape=(4, 4, 3), masks=None, active=None):
        self.image = np.full(shape, 0.2, np.float32)
        self.masks = masks or {}
        self.active_mask_id = active
        self.calls = []

    def apply_edit(self, arr, metadata=None, step_name=None):
        self.calls.append((arr, metadata, step_name))


def _spec(core=None, **kw):
    kw.setdefault("step_name", lambda p, masked: "T masked" if masked else "T")
    return ToolSpec(id="t", name="T", summary="", core=core or (lambda i, p, tc: i * 0 + 1.0), **kw)


def _half_mask():
    m = np.zeros((4, 4), np.float32)
    m[:, 2:] = 1.0
    return m


def _ones():
    return np.ones((4, 4, 3), np.float32)


def test_source_float_scales_integers_and_normalises_large_floats():
    assert source_float(np.full((2, 2), 65535, np.uint16)).max() == pytest.approx(1.0)
    assert source_float(np.full((2, 2), 255, np.uint8)).max() == pytest.approx(1.0)
    assert source_float(np.full((2, 2), 100.0, np.float32)).max() == pytest.approx(1.0)
    assert source_float(np.full((2, 2), 0.5, np.float64)).dtype == np.float32
    assert source_float(np.zeros((0, 3))) is None


def test_blend_with_mask_array_mono_and_colour():
    base, out = np.zeros((4, 4), np.float32), np.ones((4, 4), np.float32)
    assert blend_with_mask_array(base, out, _half_mask())[0].tolist() == [0, 0, 1, 1]
    r = blend_with_mask_array(np.zeros((4, 4, 3), np.float32), _ones(), _half_mask())
    assert r[0, 0].tolist() == [0, 0, 0] and r[0, 3].tolist() == [1, 1, 1]


def test_active_mask_array_opacity_resize_and_absence():
    doc = _Doc(masks={"m": _Mask(_half_mask(), opacity=0.5)}, active="m")
    m = active_mask_array(doc)
    assert m.shape == (4, 4) and m.max() == pytest.approx(0.5)
    doc.masks["m"] = _Mask(np.full((2, 2), 255, np.uint8))     # resized, integer mask scaled
    m = active_mask_array(doc)
    assert m.shape == (4, 4) and m.max() == pytest.approx(1.0)
    assert active_mask_array(_Doc()) is None
    assert active_mask_array(_Doc(active="missing")) is None


def test_one_undo_step_with_spec_label_and_standard_metadata():
    doc = _Doc()
    apply_result(doc, _ones(), spec=_spec(), params={"a": 1})
    assert len(doc.calls) == 1
    arr, meta, step = doc.calls[0]
    assert arr.dtype == np.float32 and step == "T"
    assert list(meta) == ["step_name", "command_id", "preset"]
    assert meta == {"step_name": "T", "command_id": "t", "preset": {"a": 1}}


def test_label_falls_back_to_spec_name():
    doc = _Doc()
    spec = ToolSpec(id="t", name="Tool Name", summary="", core=lambda i, p, tc: i)
    apply_result(doc, _ones(), spec=spec, params={})
    assert doc.calls[0][2] == "Tool Name"


def test_mask_blend_and_masked_label():
    doc = _Doc()
    apply_result(doc, _ones(), spec=_spec(), params={},
                 base=np.zeros((4, 4, 3), np.float32), mask=_half_mask())
    arr, meta, step = doc.calls[0]
    assert arr[0, 0].tolist() == [0, 0, 0] and arr[0, 3].tolist() == [1, 1, 1]
    assert step == "T masked" and meta["step_name"] == "T masked"


def test_blend_arithmetic_with_opacity_and_caller_supplied_inverted_or_protect_mask():
    """Blend arithmetic only: opacity comes from active_mask_array; the inverted
    and fully-protecting masks are built by the test, not by any invert/protect option."""
    doc = _Doc(masks={"m": _Mask(_half_mask(), opacity=0.5)}, active="m")
    base = np.zeros((4, 4, 3), np.float32)
    mask = active_mask_array(doc)
    apply_result(doc, _ones(), spec=_spec(), params={}, base=base, mask=mask)
    assert doc.calls[0][0][0, 3, 0] == pytest.approx(0.5)
    doc.calls.clear()
    apply_result(doc, _ones(), spec=_spec(), params={}, base=base, mask=1.0 - mask)   # inverted
    a = doc.calls[0][0]
    assert a[0, 0, 0] == pytest.approx(1.0) and a[0, 3, 0] == pytest.approx(0.5)
    doc.calls.clear()
    apply_result(doc, _ones(), spec=_spec(), params={}, base=base,
                 mask=np.zeros((4, 4), np.float32))                                   # fully protected
    assert not doc.calls[0][0].any()


def test_masked_flag_override_without_blending():
    doc = _Doc()
    apply_result(doc, _ones(), spec=_spec(), params={}, masked=True)
    assert doc.calls[0][2] == "T masked"


def test_mono_document_keeps_its_layout():
    for shape in ((4, 4), (4, 4, 1)):
        doc = _Doc(shape=shape)
        apply_result(doc, _ones(), spec=_spec(), params={})
        assert doc.calls[0][0].shape == shape


def test_metadata_ordering_info_then_hook_and_undo_name():
    doc = _Doc()
    spec = _spec(edit_metadata=lambda p, masked, out, tc: {"b": masked, "x": "hook"})
    tc = ToolContext(info={"edit_metadata": {"a": 1, "x": "info", "preset": "mine"},
                           "undo_name": "Other"})
    apply_result(doc, _ones(), spec=spec, params={}, tc=tc, masked=True)
    _, meta, step = doc.calls[0]
    assert list(meta)[:3] == ["step_name", "command_id", "preset"]    # standard keys first
    assert meta["a"] == 1 and meta["b"] is True
    assert meta["x"] == "hook"                 # the hook beats the info notes
    assert meta["preset"] == "mine"            # extras may override standard keys
    assert meta["step_name"] == "T masked"     # undo_name relabels the undo step only
    assert step == "Other"


def test_metadata_argument_replaces_everything():
    doc = _Doc()
    spec = _spec(edit_metadata=lambda p, m, o, tc: {"hook": True})
    apply_result(doc, _ones(), spec=spec, params={"a": 1},
                 tc=ToolContext(info={"undo_name": "ABE", "edit_metadata": {"n": 1}}),
                 metadata={"step_name": "X", "own": {"k": 1}})
    _, meta, step = doc.calls[0]
    assert meta == {"step_name": "X", "own": {"k": 1}} and step == "ABE"


def test_describe_runs_unless_disabled_and_never_breaks_the_edit():
    seen = []
    spec = _spec(describe=lambda p, tc, masked: seen.append((p, masked)))
    tc = ToolContext()
    apply_result(_Doc(), _ones(), spec=spec, params={"a": 1}, tc=tc)
    assert seen == [({"a": 1}, False)]
    apply_result(_Doc(), _ones(), spec=spec, params={}, tc=tc, describe=False)
    assert len(seen) == 1
    doc = _Doc()
    apply_result(doc, _ones(), spec=_spec(describe=lambda p, tc, m: 1 / 0), params={}, tc=tc)
    assert len(doc.calls) == 1


def test_run_core_on_document_end_to_end_with_mask_and_legacy_context():
    class Legacy:
        def __init__(self):
            self.logs = []
            self.log = self.logs.append
            self.warn = lambda m: None

    doc = _Doc(masks={"m": _Mask(_half_mask())}, active="m")
    seen = {}

    def core(img, params, tc):
        seen["mono"], seen["params"] = tc.is_mono, params
        return np.ones_like(img)

    run_core_on_document(_spec(core=core), doc, {"a": 1}, Legacy())
    arr, meta, step = doc.calls[0]
    assert seen == {"mono": False, "params": {"a": 1}}
    assert arr[0, 0].tolist() == pytest.approx([0.2] * 3) and arr[0, 3].tolist() == [1, 1, 1]
    assert step == "T masked" and meta["preset"] == {"a": 1}


def test_spec_run_goes_through_apply_result():
    doc = _Doc()
    _spec().run(doc, {}, ToolContext())
    assert len(doc.calls) == 1 and doc.calls[0][2] == "T"


def test_honors_mask_false_ignores_the_active_mask():
    doc = _Doc(masks={"m": _Mask(_half_mask())}, active="m")
    run_core_on_document(_spec(honors_mask=False), doc, {}, ToolContext())
    assert doc.calls[0][0].min() == pytest.approx(1.0)


def test_core_returning_none_makes_no_edit():
    doc = _Doc()
    run_core_on_document(_spec(core=lambda i, p, tc: None), doc, {}, ToolContext())
    assert doc.calls == []


def test_tool_failed_propagates_and_leaves_the_document_alone():
    def core(img, params, tc):
        raise ToolFailed("Too few stars")

    doc = _Doc()
    with pytest.raises(ToolFailed, match="Too few stars"):
        run_core_on_document(_spec(core=core), doc, {}, ToolContext())
    assert doc.calls == []


@pytest.mark.parametrize("shape,out_shape", [
    ((4, 4), (4, 4)), ((4, 4), (4, 4, 1)), ((4, 4), (4, 4, 3)),
    ((4, 4, 1), (4, 4)), ((4, 4, 1), (4, 4, 1)), ((4, 4, 1), (4, 4, 3)),
])
def test_masked_mono_document_blends_and_squeezes(shape, out_shape):
    doc = _Doc(shape=shape)
    apply_result(doc, np.ones(out_shape, np.float32), spec=_spec(), params={},
                 base=np.zeros(shape, np.float32), mask=_half_mask())
    arr = doc.calls[0][0]
    assert arr.shape == shape          # layout of the document is kept
    assert arr.reshape(4, 4)[0].tolist() == [0, 0, 1, 1]


def test_unmasked_mono_and_colour_still_work():
    doc = _Doc(shape=(4, 4))
    apply_result(doc, np.ones((4, 4, 3), np.float32), spec=_spec(), params={})
    assert doc.calls[0][0].shape == (4, 4)
    doc = _Doc()
    apply_result(doc, _ones(), spec=_spec(), params={})
    assert doc.calls[0][0].shape == (4, 4, 3)


def test_blend_with_mask_array_single_channel_axis():
    r = blend_with_mask_array(np.zeros((4, 4, 1), np.float32), np.ones((4, 4, 1), np.float32),
                              _half_mask())
    assert r.shape == (4, 4, 1)


def test_opacity_zero_is_treated_as_unset_like_the_legacy_tools():
    # Pins legacy behaviour (stat_stretch, multiscale_decomp, histogram_transform_pro):
    # opacity 0.0 acts as 1.0. Changing this is a conscious decision; update this test with it.
    doc = _Doc(masks={"m": _Mask(_half_mask(), opacity=0.0)}, active="m")
    assert active_mask_array(doc).max() == pytest.approx(1.0)


def test_apply_result_with_none_is_a_noop():
    doc = _Doc()
    assert apply_result(doc, None, spec=_spec(), params={}, base=np.zeros((4, 4, 3)),
                        mask=_half_mask()) is None
    assert doc.calls == []


def test_source_float_none():
    assert source_float(None) is None


def test_describe_failure_is_logged_not_raised():
    warns = []
    tc = ToolContext(warn=warns.append)
    doc = _Doc()
    apply_result(doc, _ones(), spec=_spec(describe=lambda p, tc, m: 1 / 0), params={}, tc=tc)
    assert len(doc.calls) == 1
    assert len(warns) == 1 and "describe failed" in warns[0]


def test_remember_failure_is_logged_through_main_not_printed(capsys):
    class Sub:
        def widget(self):
            return object()

    class Mdi:
        def activeSubWindow(self):
            return Sub()

    class Main:
        mdi = Mdi()

        def __init__(self):
            self.logs = []

        def _log(self, m):
            self.logs.append(m)

        def remember_last_headless_command(self, **kw):
            raise RuntimeError("boom")

    main = Main()
    apply_result(_Doc(), _ones(), spec=_spec(), params={}, main=main)
    assert any("boom" in m for m in main.logs)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("shape", [(4, 4), (4, 4, 1), (4, 4, 3)])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("out_ch", [None, 1, 3])
def test_committed_image_has_the_documents_layout(shape, masked, out_ch):
    doc = _Doc(shape=shape)
    out_shape = (4, 4) if out_ch is None else (4, 4, out_ch)
    if len(shape) == 3 and shape[2] == 3:
        out_shape = (4, 4, 3)
    kw = dict(base=np.zeros(shape, np.float32), mask=_half_mask()) if masked else {}
    apply_result(doc, np.ones(out_shape, np.float32), spec=_spec(), params={}, **kw)
    arr = doc.calls[0][0]
    assert arr.shape == shape and arr.dtype == np.float32
    if masked:
        assert arr.reshape(4, 4, -1)[0, :, 0].tolist() == [0, 0, 1, 1]
