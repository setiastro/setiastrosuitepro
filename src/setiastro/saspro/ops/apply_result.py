# src/setiastro/saspro/ops/apply_result.py
"""
The one step that turns a core's output into an edit of a document: read the
source, blend the active mask, name the undo step, apply, describe. Every dialog,
preset and CLI path commits through `apply_result` instead of its own blend helper.
"""
from __future__ import annotations

import numpy as np

from setiastro.saspro.ops.tool_context import ToolContext, context_from_legacy
from setiastro.saspro.ops.tool_registry import ToolSpec


def source_float(src, scale_floats: bool = True) -> np.ndarray | None:
    """
    A document image as float32 in [0,1]-ish: what every core is given.

    Integers are divided by their type's maximum and clipped to [0, 1]. Floats are
    divided by their maximum when it is above 5 (`scale_floats=False`: left as they
    are, for a tool that clips them itself, as Levels does).

    A float32 image that needs no scaling is handed over as it is, without a copy
    (a 60 MP colour frame is 720 MB): cores must not write into their input. None
    does; each returns a new array, and apply_result copies an output that still
    shares memory with the document.
    """
    if src is None:
        return None
    src = np.asarray(src)
    if src.size == 0:
        return None
    if np.issubdtype(src.dtype, np.integer):
        f = src.astype(np.float32)
        f /= np.float32(np.iinfo(src.dtype).max)
        np.clip(f, 0.0, 1.0, out=f)
        return f
    f = src.astype(np.float32, copy=False)
    if scale_floats:
        mx = float(f.max())
        if mx > 5.0:
            f = f / mx
    return f


def active_mask_array(doc) -> np.ndarray | None:
    """The document's active mask as HxW float32 in [0, 1], opacity applied; or None."""
    try:
        mid = getattr(doc, "active_mask_id", None)
        if not mid:
            return None
        layer = getattr(doc, "masks", {}).get(mid)
        if layer is None:
            return None
        m = np.asarray(getattr(layer, "data", None))
        if m is None or m.size == 0:
            return None
        if m.ndim == 3 and m.shape[2] == 1:
            m = m[..., 0]
        elif m.ndim == 3:
            m = (0.2126 * m[..., 0] + 0.7152 * m[..., 1] + 0.0722 * m[..., 2])
        orig = m
        if orig.dtype.kind in "ui":
            m = orig.astype(np.float32) / float(np.iinfo(orig.dtype).max)
        else:
            m = orig.astype(np.float32, copy=False)
        m = np.clip(m, 0.0, 1.0)
        th, tw = doc.image.shape[:2]
        sh, sw = m.shape[:2]
        if (sh, sw) != (th, tw):
            yi = (np.linspace(0, sh - 1, th)).astype(np.int32)
            xi = (np.linspace(0, sw - 1, tw)).astype(np.int32)
            m = m[yi][:, xi]
        # Deliberate: opacity 0.0 counts as "unset" (1.0), exactly as the legacy
        # tools (stat_stretch, multiscale_decomp, histogram_transform_pro) do.
        opacity = float(getattr(layer, "opacity", 1.0) or 1.0)
        if opacity < 1.0:
            m *= opacity
        return m
    except Exception:
        return None


def blend_with_mask_array(base: np.ndarray, out: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """out where the mask is 1, base where it is 0."""
    m = mask[..., None] if (out.ndim == 3 and mask.ndim == 2 and out.shape[:2] == mask.shape) else mask
    return base * (1.0 - m) + out * m


def apply_result(doc, out: np.ndarray, *, spec: ToolSpec, params: dict,
                 base: np.ndarray | None = None, mask: np.ndarray | None = None,
                 tc: ToolContext | None = None, main=None, masked: bool | None = None,
                 record_replay: bool = True, describe: bool = True,
                 metadata: dict | None = None) -> None:
    """
    Commit a core's output to `doc` as ONE undo step.

    `base` is the unedited float image and `mask` the active mask (None for no
    mask): when both are given, the result is blended toward `base` here; a mask
    without a base raises ValueError. A caller whose `out` already has the mask
    blended in passes neither (and `masked=` for the label). `main=None` skips the window bookkeeping (stop
    autostretch, console line, replay record) for a dialog that does its own;
    `describe=False` skips `spec.describe` likewise. The committed image
    keeps the document's layout: (H,W) stays (H,W), (H,W,1) stays (H,W,1); a
    three-channel result for a mono document is squeezed to one channel before the blend. `out=None` is a no-op: no edit, no undo step.

    Call it on the GUI thread (it edits the document and touches the window).
    `out` may be committed without a copy, so the core must not reuse or modify
    its output buffer after the call. An `out` that shares memory with the
    document's current image (a core that hands its input back) is copied first.

    The edit's metadata is, in order (later keys win): the standard keys
    `step_name`, `command_id`, `preset`; the dict in `tc.info["edit_metadata"]`
    (notes a core or caller leaves); `spec.edit_metadata(params, masked, out, tc)`.
    `metadata=` replaces all of that with exactly that dict, for a dialog whose old edit
    recorded different keys than the core's (ABE's Apply: no `command_id`/`preset`, its own
    `abe` dict).

    The undo label is `tc.info["undo_name"]` if set, else `spec.step_name(params,
    masked)`, else `spec.name`; the `step_name` metadata key is always the latter
    unless `edit_metadata` overrides it.
    """
    if out is None:
        return
    if mask is not None and base is None:
        raise ValueError(f"{spec.name}: apply_result got mask= without base=; the mask "
                         "needs the unedited image to blend toward")
    if np.may_share_memory(out, doc.image):
        out = np.array(out, copy=True)    # never adopt (a view of) the image being replaced
    keep_hw1 = doc.image.ndim == 3 and doc.image.shape[-1] == 1
    if doc.image.ndim == 2 or keep_hw1:
        # mono document: bring out and base to HxW before blending
        if out.ndim == 3:
            out = out[..., 0]
        if base is not None and base.ndim == 3:
            base = base[..., 0]
    if mask is not None and base is not None:
        out = blend_with_mask_array(base.astype(np.float32, copy=False), out, mask)
    if keep_hw1 and out.ndim == 2:
        out = out[..., None]      # the document's own layout: (H,W,1) stays (H,W,1)
    if masked is None:
        masked = mask is not None
    info = tc.info if tc is not None else {}
    step = spec.step_name(params, masked) if spec.step_name else spec.name
    if metadata is not None:
        meta = dict(metadata)
    else:
        meta = {"step_name": step, "command_id": spec.id, "preset": dict(params)}
        meta.update(info.get("edit_metadata") or {})
        if spec.edit_metadata is not None:
            meta.update(spec.edit_metadata(params, masked, out, tc))
    doc.apply_edit(
        out.astype(np.float32, copy=False),
        metadata=meta,
        step_name=info.get("undo_name") or step,
    )
    if describe and spec.describe is not None and tc is not None:
        try:
            spec.describe(params, tc, masked)
        except Exception as e:
            tc.warn(f"{spec.name}: describe failed: {e}")
    _after_apply(spec, params, masked, main, record_replay)


def _after_apply(spec: ToolSpec, params: dict, masked: bool, main, record_replay: bool) -> None:
    """What the window does after any edit: stop the stretched view, log, remember for replay."""
    if main is None or not hasattr(main, "mdi"):
        return
    try:
        sub = main.mdi.activeSubWindow()
    except Exception:
        sub = None
    if not sub:
        return
    view = sub.widget()
    if getattr(view, "autostretch_enabled", False):
        view.set_autostretch(False)
    if spec.log_line is not None and hasattr(main, "_log"):
        main._log(spec.log_line(params, masked))
    if record_replay:
        mw = main
        while mw is not None and not hasattr(mw, "remember_last_headless_command"):
            mw = mw.parent() if hasattr(mw, "parent") else None
        if mw is not None:
            try:
                mw.remember_last_headless_command(
                    command_id=spec.id, preset=params, description=spec.name)
            except Exception as e:
                if hasattr(main, "_log"):
                    main._log(f"Failed to remember {spec.name} last headless command: {e}")


def run_core_on_document(spec: ToolSpec, doc, preset: dict, tc, main=None) -> None:
    """
    Run a migrated tool on `doc`: source -> core -> mask -> one undo step.

    `tc` is a ToolContext, or the legacy run context (anything with .log/.warn, and
    optionally .main), which is wrapped here; that is how `ToolSpec.run` calls it.
    """
    if not isinstance(tc, ToolContext):
        if main is None:
            main = getattr(tc, "main", None)
        tc = context_from_legacy(tc)
    imgf = source_float(doc.image, getattr(spec, "scale_float_source", True))
    if imgf is None:
        return
    tc.is_mono = imgf.ndim == 2 or (imgf.ndim == 3 and imgf.shape[2] == 1)
    mask = active_mask_array(doc) if spec.honors_mask else None
    out = spec.core(imgf, dict(preset or {}), tc)
    if out is None:
        return
    apply_result(doc, out, spec=spec, params=_resolved(spec, preset), base=imgf, mask=mask, tc=tc, main=main)


def _resolved(spec: ToolSpec, preset: dict | None) -> dict:
    """The preset recorded with the edit: every key, defaults filled in."""
    fn = getattr(spec.core, "resolve_params", None)
    return fn(preset or {}) if fn else {**spec.defaults(), **(preset or {})}
