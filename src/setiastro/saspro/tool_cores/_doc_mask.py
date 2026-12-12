# src/setiastro/saspro/tool_cores/_doc_mask.py
"""
The document mask as Remove Green, Background Neutralization and White Balance always read it
(widgets.image_utils.extract_mask_from_document: clipped to [0, 1], the layer's opacity
ignored, integer masks not rescaled), and the run-on-a-document step that commits with it.
`ops.apply_result.active_mask_array` reads masks differently (it applies opacity), so these
tools hand `apply_result` their own mask to keep every pixel as it was.
"""
from __future__ import annotations

import numpy as np


def legacy_mask(doc, resize: bool = False) -> np.ndarray | None:
    """The active mask, HxW float32 in [0, 1]; with `resize`, nearest-resized to the image (cv2)."""
    from setiastro.saspro.widgets.image_utils import extract_mask_from_document
    m = extract_mask_from_document(doc)
    if m is None or not resize:
        return m
    h, w = np.asarray(doc.image).shape[:2]
    if m.shape != (h, w):
        import cv2
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    return m


def legacy_source(doc, scale_over_one: bool = False) -> np.ndarray | None:
    """
    The document image as these three tools always read it: float32, integers
    scaled by their type (to_float01), floats clipped to [0, 1] (White Balance, Remove
    Green); with `scale_over_one`, floats divided by their finite max when it is above 1
    instead (Background Neutralization, whose core normalises the same way, so the
    masked blend and the core see the same scale). Not `apply_result.source_float`,
    which divides floats by their max only above 5: one hot pixel above 5 in a [0, 1]
    frame would darken the whole result.

    Like source_float, an in-range float32 image is handed over without a copy
    (as these tools always read it); the cores never write into their input.
    """
    src = np.asarray(doc.image)
    if src.size == 0:
        return None
    if scale_over_one and src.dtype.kind == "f":
        f = src.astype(np.float32, copy=False)
        mx = float(np.nanmax(f))
        if mx > 1.0 and np.isfinite(mx):
            f = f / mx
        return f
    from setiastro.saspro.widgets.image_utils import to_float01
    return to_float01(src)


def run_core_with_legacy_mask(spec, doc, preset: dict, tc, main=None, resize: bool = False,
                              scale_over_one: bool = False) -> None:
    """`ops.apply_result.run_core_on_document` with the source read by `legacy_source`
    and the mask read by `legacy_mask`."""
    from setiastro.saspro.ops.apply_result import _resolved, apply_result
    from setiastro.saspro.ops.tool_context import ToolContext, context_from_legacy
    if not isinstance(tc, ToolContext):
        if main is None:
            main = getattr(tc, "main", None)
        tc = context_from_legacy(tc)
    imgf = legacy_source(doc, scale_over_one)
    if imgf is None:
        return
    tc.is_mono = imgf.ndim == 2 or (imgf.ndim == 3 and imgf.shape[2] == 1)
    mask = legacy_mask(doc, resize)
    out = spec.core(imgf, dict(preset or {}), tc)
    if out is None:
        return
    apply_result(doc, out, spec=spec, params=_resolved(spec, preset), base=imgf, mask=mask, tc=tc, main=main)
