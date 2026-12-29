# src/setiastro/saspro/tool_cores/wavescale_hdr.py
"""
WaveScale HDR as a function: float image in, float image out.

WaveScale HDR builds its own luminance mask (the "HDR Mask") and multiplies the
document's active mask into it, so the mask is an input of the core
(`tc.settings["mask"]`, 2-D float32 at the image size, or absent) and the
tool does not use apply_result's mask blend (`honors_mask=False`). The mask the
blend used is left in `tc.info["mask"]` for `--save-mask`.

Needs no widget and no QApplication.
"""
from __future__ import annotations

import numpy as np

from setiastro.saspro.ops.tool_registry import Param, ToolContext, ToolSpec, register

from setiastro.saspro.tool_specs.wavescale_hdr import DECL, PARAMS   # noqa: E402  (the declaration; no heavy imports)


def resolve_params(preset: dict | None) -> dict:
    """The full parameter set a preset means, on the grid the dialog's sliders use."""
    from setiastro.saspro.wavescale_hdr_math import clamp_amount, clamp_dim_gamma
    p = dict(preset or {})
    return {
        "n_scales": max(2, min(10, int(p.get("n_scales", 5)))),
        "compression_factor": int(max(10, min(500, round(float(p.get("compression_factor", 1.5)) * 100)))) / 100.0,
        "mask_gamma": int(max(10, min(1000, round(float(p.get("mask_gamma", 5.0)) * 100)))) / 100.0,
        "dim_gamma": clamp_dim_gamma(p.get("dim_gamma", 0.0)),      # 0 = Auto
        "amount": clamp_amount(p.get("amount", 1.0)),
    }


def core(image: np.ndarray, preset: dict, tc: ToolContext) -> np.ndarray:
    from setiastro.saspro.wavescale_hdr_math import compute_wavescale_hdr, _B3, blend_amount
    p = resolve_params(preset)
    img = np.asarray(image, dtype=np.float32)
    if img.ndim == 2:
        rgb, mono_shape = np.repeat(img[:, :, None], 3, axis=2), img.shape
    elif img.ndim == 3 and img.shape[2] == 1:
        rgb, mono_shape = np.repeat(img, 3, axis=2), img.shape
    else:
        rgb, mono_shape = img[:, :, :3], None
    rgb = np.clip(rgb, 0.0, 1.0).astype(np.float32, copy=False)

    transformed, mask = compute_wavescale_hdr(
        rgb, p["n_scales"], p["compression_factor"], p["mask_gamma"], _B3,
        dim_gamma=(p["dim_gamma"] or None))
    m_doc = tc.settings.get("mask")
    if m_doc is not None:
        mask = np.clip(mask * m_doc, 0.0, 1.0)
    m3 = np.repeat(mask[..., None], 3, axis=2)
    out = rgb * (1.0 - m3) + transformed * m3
    out = blend_amount(rgb, out.astype(np.float32, copy=False), p["amount"])

    if mono_shape is not None:
        out = np.mean(out, axis=2, dtype=np.float32)
        if len(mono_shape) == 3:
            out = out[:, :, None]
    tc.info["mask"] = np.asarray(mask, dtype=np.float32)
    return np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)


core.resolve_params = resolve_params


def step_name(p: dict, masked: bool) -> str:
    return "WaveScale HDR"


def apply_wavescale_hdr_to_doc(doc, preset: dict | None = None, mask_out: list | None = None) -> None:
    """
    WaveScale HDR straight onto `doc`, with no dialog, thread or event loop:
    the steps the dialog takes in headless mode (_start_preview -> HDRWorker
    -> _on_finished -> _apply_to_doc), with its slider clamps and 0.01
    quantisation. Raises on failure where the dialog would show a box. Used
    by the command-line tool, which has no one to dismiss a box.

    mask_out: a list to receive the mask the blend used (2-D float32, the
    dialog's "HDR Mask" window at full size), appended once the edit is applied.
    """
    import numpy as np
    from setiastro.saspro.ops.apply_result import apply_result
    from setiastro.saspro.ops.tool_registry import ToolContext
    from setiastro.saspro.tool_cores.wavescale_dark_enhance import _get_doc_active_mask_2d

    p = resolve_params(preset)
    base = getattr(doc, "image", None)
    if base is None:
        raise RuntimeError("Document has no image.")
    img = np.asarray(base, dtype=np.float32)
    m_doc = _get_doc_active_mask_2d(doc, target_hw=img.shape[:2])
    tc = ToolContext(settings={"mask": m_doc},
                     is_mono=img.ndim == 2 or (img.ndim == 3 and img.shape[2] == 1))
    out = SPEC.core(img, p, tc)
    apply_result(doc, out, spec=SPEC, params=p, tc=tc, masked=m_doc is not None)
    if mask_out is not None:
        mask_out.append(tc.info["mask"])


def _run(doc, preset, ctx):
    """Command line and scripts: no dialog, thread or event loop; the HDR mask goes to ctx.masks."""
    apply_wavescale_hdr_to_doc(doc, preset, mask_out=getattr(ctx, "masks", None))


SPEC = DECL.bind(core=core, step_name=step_name, run=_run)
