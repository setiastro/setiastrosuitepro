# src/setiastro/saspro/tool_cores/morphology.py
"""
Morphological Operations as a function: float image in, float image out.

Erosion, dilation, opening or closing with an elliptical kernel. The dialog
(morphology.py), the command line, shortcuts and drops all end up here. Needs
no widget and no QApplication.
"""
from __future__ import annotations

import cv2
import numpy as np

from setiastro.saspro.ops.tool_registry import Param, ToolContext, ToolSpec, register

from setiastro.saspro.tool_specs.morphology import DECL, PARAMS   # noqa: E402  (the declaration; no heavy imports)

# ---------------- Core ----------------
# The operation runs on the float32 data itself (cv2 erode/dilate/morphologyEx
# take CV_32F directly), so the result keeps full 32-bit precision. It used to
# run on 8-bit data and come back in 1/255 steps. Erosion and dilation are a
# min / max over the kernel, so every result value is an input value (inside
# [0, 1]). Only the preview is 8-bit; it is the same picture the 8-bit
# pipeline showed, since truncating to 8 bits commutes with min and max.
def _morph_base(img: np.ndarray) -> np.ndarray:
    """float32 input of apply_morphology for an image already clipped to [0..1]
    float32: (H,W) for mono / (H,W,1), (H,W,3) for RGB. No copy when contiguous."""
    if img.ndim == 2 or (img.ndim == 3 and img.shape[2] == 1):
        return np.ascontiguousarray(img.squeeze(), dtype=np.float32)
    if img.ndim == 3 and img.shape[2] == 3:
        return np.ascontiguousarray(img, dtype=np.float32)
    raise ValueError("Input image must be mono (H,W)/(H,W,1) or RGB (H,W,3).")

def _morph_op(base: np.ndarray, operation: str, kernel_size: int, iterations: int) -> np.ndarray:
    if kernel_size % 2 == 0: kernel_size += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    # OpenCV morphology functions handle multi-channel images natively (independent channels)
    if operation == "erosion":  return cv2.erode(base, kernel, iterations=iterations)
    if operation == "dilation": return cv2.dilate(base, kernel, iterations=iterations)
    if operation == "opening":  return cv2.morphologyEx(base, cv2.MORPH_OPEN, kernel, iterations=iterations)
    if operation == "closing":  return cv2.morphologyEx(base, cv2.MORPH_CLOSE, kernel, iterations=iterations)
    raise ValueError(f"Unsupported morphological operation: {operation}")

def _morph_out_f01(out: np.ndarray, was_hw1: bool) -> np.ndarray:
    """The float32 result back in the input's shape ((H,W,1) stays (H,W,1))."""
    return out[..., None] if was_hw1 else out

def apply_morphology(image: np.ndarray, *, operation: str = "erosion",
                     kernel_size: int = 3, iterations: int = 1) -> np.ndarray:
    if image is None:
        raise ValueError("image is None")
    img = np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0)
    was_hw1 = (img.ndim == 3 and img.shape[2] == 1)
    out = _morph_op(_morph_base(img), operation, kernel_size, iterations)
    return _morph_out_f01(out, was_hw1)



def resolve_params(preset: dict | None) -> dict:
    p = preset or {}
    return {"operation": str(p.get("operation", "erosion")),
            "kernel": int(p.get("kernel", 3)),
            "iterations": int(p.get("iterations", 1))}


def core(image: np.ndarray, preset: dict, tc: ToolContext) -> np.ndarray:
    p = resolve_params(preset)
    out = apply_morphology(image, operation=p["operation"], kernel_size=p["kernel"],
                           iterations=p["iterations"])
    tc.info["shape"] = out.shape
    return np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)


core.resolve_params = resolve_params


def step_name(p: dict, masked: bool) -> str:
    return "Morphology"


def describe(p: dict, tc: ToolContext, masked: bool) -> None:
    from setiastro.saspro.console_lines import _describe_morphology
    q = resolve_params(p)
    _describe_morphology(q["operation"], q["kernel"], q["iterations"], tc.info["shape"], masked)


def blend_active_mask(doc, out: np.ndarray):
    """
    The tool's own mask rule (mean of RGB masks, normalised, nearest-resized, no
    opacity) and clipped blend toward the document's current pixels.
    Returns (out, mask_or_None).
    """
    from setiastro.saspro.widgets.image_utils import blend_with_mask, extract_mask_resized
    H, W = out.shape[:2]
    m = extract_mask_resized(doc, H, W)
    if m is None:
        return out, None
    base = np.asarray(doc.image, dtype=np.float32)
    base = np.clip(base, 0.0, 1.0)
    return blend_with_mask(base, out, m).astype(np.float32, copy=False), m


def commit(doc, out: np.ndarray, p: dict, tc: ToolContext, masked: bool) -> None:
    from setiastro.saspro.ops.apply_result import apply_result
    apply_result(doc, out, spec=SPEC, params=p, tc=tc, masked=masked)


def apply_to_document(doc, preset: dict | None) -> None:
    """Shortcuts, drops, replay and the command line."""
    if doc is None or getattr(doc, "image", None) is None:
        raise RuntimeError("Document has no image.")
    p = resolve_params(preset)
    tc = ToolContext()
    out = core(np.asarray(doc.image), p, tc)
    out, m = blend_active_mask(doc, out)
    commit(doc, out, p, tc, m is not None)


def run(doc, preset: dict, ctx) -> None:
    apply_to_document(doc, preset)


SPEC = DECL.bind(core=core, step_name=step_name, describe=describe, run=run)
