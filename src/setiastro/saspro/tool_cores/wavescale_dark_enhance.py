# src/setiastro/saspro/tool_cores/wavescale_dark_enhance.py
"""
WaveScale Dark Enhancer as a function: float image in, float image out.

Like WaveScale HDR it builds its own mask (the darkness mask) and multiplies the
document's active mask into it, so the mask is an input of the core
(`tc.settings["mask"]`, 2-D float32 at the image size, or absent) and the tool
does not use apply_result's mask blend (`honors_mask=False`). The darkness mask
the enhancement used is left in `tc.info["mask"]` for `--save-mask`.

Needs no widget and no QApplication.
"""
from __future__ import annotations

import numpy as np

from setiastro.saspro.ops.tool_registry import Param, ToolContext, ToolSpec, register

from setiastro.saspro.tool_specs.wavescale_dark_enhance import DECL, PARAMS   # noqa: E402  (the declaration; no heavy imports)


def resolve_params(preset: dict | None) -> dict:
    """The full parameter set a preset means, clamped to the dialog's ranges."""
    from setiastro.saspro.wavescale_hdr_math import clamp_amount
    p = dict(preset or {})
    try:
        n_scales = int(np.clip(p.get("n_scales", 6), 2, 10))
        boost = float(np.clip(p.get("boost_factor", 5.0), 0.10, 10.00))
        mgamma = float(np.clip(p.get("mask_gamma", 1.0), 0.10, 10.00))
        iters = int(np.clip(p.get("iterations", 2), 1, 10))
    except Exception:
        n_scales = int(p.get("n_scales", 6))
        boost = float(p.get("boost_factor", 5.0))
        mgamma = float(p.get("mask_gamma", 1.0))
        iters = int(p.get("iterations", 2))
    # presets made before Amount existed have no key: full effect, as they ran then
    return {
        "n_scales": n_scales,
        "boost_factor": boost,
        "mask_gamma": mgamma,
        "iterations": iters,
        "amount": clamp_amount(p.get("amount", 1.0)),
    }


def core(image: np.ndarray, preset: dict, tc: ToolContext) -> np.ndarray:
    from setiastro.saspro.wavescale_dse_math import compute_wavescale_dse
    from setiastro.saspro.wavescale_hdr_math import blend_amount
    p = resolve_params(preset)
    base = np.asarray(image, dtype=np.float32)
    was_mono = False
    mono_shape = None
    if base.ndim == 2:
        was_mono = True
        mono_shape = base.shape
        img = np.repeat(base[:, :, None], 3, axis=2)
    elif base.ndim == 3 and base.shape[2] == 1:
        was_mono = True
        mono_shape = base.shape
        img = np.repeat(base, 3, axis=2)
    else:
        img = base[:, :, :3]
    img = np.clip(img, 0.0, 1.0).astype(np.float32, copy=False)

    doc_mask = tc.settings.get("mask")
    out, mask_used = compute_wavescale_dse(
        img,
        n_scales=p["n_scales"],
        boost_factor=p["boost_factor"],
        mask_gamma=p["mask_gamma"],
        iterations=p["iterations"],
        external_mask=doc_mask,
    )
    if doc_mask is not None:
        m3 = np.repeat(doc_mask[:, :, None], 3, axis=2).astype(np.float32)
        blended = img * (1.0 - m3) + out * m3
    else:
        blended = out
    blended = blend_amount(img, np.asarray(blended, dtype=np.float32), p["amount"])

    result = blended
    if was_mono:
        mono = np.mean(result, axis=2, dtype=np.float32)
        if mono_shape and len(mono_shape) == 3 and mono_shape[2] == 1:
            mono = mono[:, :, None]
        result = mono

    tc.info["mask"] = np.asarray(mask_used, dtype=np.float32)
    tc.info["dse"] = {"n_scales": p["n_scales"], "boost": p["boost_factor"],
                      "mask_gamma": p["mask_gamma"], "iterations": p["iterations"],
                      "masked": doc_mask is not None,
                      "mask_mean": float(np.mean(mask_used[::4, ::4], dtype=np.float64))}
    tc.info["was_mono"] = was_mono
    return np.clip(result, 0.0, 1.0).astype(np.float32, copy=False)


core.resolve_params = resolve_params


def step_name(p: dict, masked: bool) -> str:
    return "WaveScale Dark Enhance"


def describe(p: dict, tc: ToolContext, masked: bool) -> None:
    """Process-console lines for one Apply (the console lives with the dialog module)."""
    info = tc.info.get("dse")
    if info is None:
        return
    from setiastro.saspro.console_lines import _describe_dse
    _describe_dse(info, resolve_params(p)["amount"], bool(tc.info.get("was_mono")))


# ─────────────────────────────────────────────────────────────────────────────
# Headless runner (exactly like UI: compute → blend by active mask → apply)
# ─────────────────────────────────────────────────────────────────────────────
def run_wavescalede_via_preset(main, preset: dict | None = None, target_doc=None,
                               mask_out: list | None = None):
    """
    mask_out: a list to receive the darkness mask the enhancement used (2-D
    float32, the dialog's mask window at full size; with several iterations,
    the last pass's), appended once the edit is applied.
    """
    import numpy as np

    p = dict(preset or {})

    # --- sanitize to UI limits so replay is clean ---
    from setiastro.saspro.tool_cores.wavescale_dark_enhance import SPEC, resolve_params
    params = resolve_params(p)

    # --- store for Replay (prefer unified helper) ---
    try:
        remember = getattr(main, "remember_last_headless_command", None)
        if remember is None:
            remember = getattr(main, "_remember_last_headless_command", None)
        if callable(remember):
            remember("wavescale_dark_enhance", params, description="WaveScale Dark Enhance")
        else:
            setattr(main, "_last_headless_command", {
                "command_id": "wavescale_dark_enhance",
                "preset": dict(params),
            })
    except Exception:
        pass

    # resolve target doc
    from setiastro.saspro.headless_utils import normalize_headless_main, unwrap_docproxy

    main, doc, _dm = normalize_headless_main(main, target_doc)
    if doc is None or getattr(doc, "image", None) is None:
        from PyQt6.QtCore import QCoreApplication
        from PyQt6.QtWidgets import QMessageBox
        QMessageBox.warning(main or None, QCoreApplication.translate("WaveScaleDSEPresetDialog", "WaveScale Dark Enhancer"), QCoreApplication.translate(
            "WaveScaleDSEPresetDialog",
            "Open an image first (File > Open, or drag a file onto SASpro), "
            "then click its window so it is the active image."))
        return

    # compute like the dialog (the core), then commit through the shared apply step
    from setiastro.saspro.ops.apply_result import apply_result
    from setiastro.saspro.ops.tool_registry import ToolContext

    base = np.asarray(doc.image, dtype=np.float32)
    # fetch active doc mask -> 2D [0..1], resized to image (same logic as dialog)
    doc_mask = _get_doc_active_mask_2d(doc, target_hw=base.shape[:2])
    tc = ToolContext(settings={"mask": doc_mask},
                     is_mono=base.ndim == 2 or (base.ndim == 3 and base.shape[2] == 1))
    result = SPEC.core(base, params, tc)

    try:
        tc.info["edit_metadata"] = {
            "wavescale_dark_enhance": dict(params),
            "masked": bool(doc_mask is not None),
            "mask_blend": "m*out + (1-m)*src" if doc_mask is not None else "none",
            "bit_depth": "32-bit floating point",
            "is_mono": (result.ndim == 2 or (result.ndim == 3 and result.shape[2] == 1)),
        }
        # describe=False: the console lines are written below, as before
        apply_result(doc, result, spec=SPEC, params=params, tc=tc, masked=doc_mask is not None,
                     describe=False)
    except Exception as e:
        from PyQt6.QtCore import QCoreApplication
        from PyQt6.QtWidgets import QMessageBox
        QMessageBox.critical(main, QCoreApplication.translate("WaveScaleDSEPresetDialog", "WaveScale Dark Enhancer"), QCoreApplication.translate("WaveScaleDSEPresetDialog", "Failed to write to document:\n{0}").format(e))
        return
    # process console: the same lines as the dialog's Apply (shortcut drops, bundles)
    if SPEC.describe is not None:
        try:
            SPEC.describe(params, tc, doc_mask is not None)
        except Exception:
            pass
    if mask_out is not None:
        mask_out.append(tc.info["mask"])


# ─────────────────────────────────────────────────────────────────────────────
# Helpers (mirror dialog’s mask resolution)
# ─────────────────────────────────────────────────────────────────────────────
def _get_doc_active_mask_2d(doc, *, target_hw):
    """
    Return the document's active mask as 2-D float32 [0..1], resized to target_hw.
    """
    mid = getattr(doc, "active_mask_id", None)
    if not mid:
        return None
    masks = getattr(doc, "masks", {}) or {}
    layer = masks.get(mid)
    if layer is None:
        return None

    data = None
    for attr in ("data", "mask", "image", "array"):
        if hasattr(layer, attr):
            val = getattr(layer, attr)
            if val is not None:
                data = val
                break
    if data is None and isinstance(layer, dict):
        for key in ("data", "mask", "image", "array"):
            if key in layer and layer[key] is not None:
                data = layer[key]
                break
    if data is None and isinstance(layer, np.ndarray):
        data = layer
    if data is None:
        return None

    m = np.asarray(data)
    if m.ndim == 3:
        m = m.mean(axis=2)

    m = m.astype(np.float32, copy=False)
    mx = float(m.max()) if m.size else 1.0
    if mx > 1.0:
        # a new array: astype(copy=False) can hand back the document's own
        # float32 mask, which `m /= mx` divided in place (the dialog's fix)
        m = m / mx
    m = np.clip(m, 0.0, 1.0)

    H, W = target_hw
    if m.shape != (H, W):
        yi = (np.linspace(0, m.shape[0] - 1, H)).astype(np.int32)
        xi = (np.linspace(0, m.shape[1] - 1, W)).astype(np.int32)
        m = m[yi][:, xi]
    return m


def _run(doc, preset, ctx):
    """Command line and scripts; the darkness mask goes to ctx.masks."""
    run_wavescalede_via_preset(getattr(ctx, "main", None), preset, target_doc=doc,
                               mask_out=getattr(ctx, "masks", None))


SPEC = DECL.bind(core=core, step_name=step_name, describe=describe, run=_run)
