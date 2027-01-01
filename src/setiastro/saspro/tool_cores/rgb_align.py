# src/setiastro/saspro/tool_cores/rgb_align.py
"""
RGB Align as a function: RGB image in, image with red and blue registered onto green out.

The core is a plain call: no thread, no event loop, no widget. The maths is
`_rgb_align_engine.RGBAligner`; the dialog runs the same class on a QThread for its
progress bar and transform report. An image without stars (for the star-matching
models) cannot be aligned: that is a `ToolFailed` ("Too few stars ..."), which is why
the spec says `needs_stars`.

Old behaviour kept: the active mask is ignored (`honors_mask=False`), the result has
the input's dtype, the undo step is plain "RGB Align".
`rgbalign.run_rgb_align_headless` (shortcuts, command line) adds the status-bar text,
the off-GUI-thread run and the optional new "RGB Aligned" document around this core.
"""
from __future__ import annotations

import numpy as np

from setiastro.saspro.ops.tool_registry import Param, ToolContext, ToolFailed, ToolSpec, register

from setiastro.saspro.tool_specs.rgb_align import DECL, PARAMS   # noqa: E402  (the declaration; no heavy imports)


def resolve_params(preset: dict | None) -> dict:
    p = dict(preset or {})
    return {
        "model": str(p.get("model", "edge")).lower(),
        "sep_sigma": float(p.get("sep_sigma", 3.0)),
    }


def core(image: np.ndarray, preset: dict, tc: ToolContext) -> np.ndarray:
    p = resolve_params(preset)
    img = np.asarray(image)
    if img.ndim != 3 or img.shape[2] < 3:
        raise ToolFailed("Image must be RGB (3 channels).")
    from setiastro.saspro.tool_cores import _rgb_align_engine as eng
    if eng.astroalign is None:
        raise ToolFailed("astroalign is not available.")

    model = "edge-sep" if p["model"] == "edge" else p["model"]
    aligner = eng.RGBAligner(img, model, sep_sigma=p["sep_sigma"])
    status = tc.settings.get("status")

    def _report(pct: int, msg: str) -> None:
        if callable(status):
            status(msg)
        if tc.progress(int(pct), 100) is False:
            aligner.cancel()

    aligner.progress_cb = _report
    aligner.translate = tc.settings.get("translate")
    try:
        return aligner.align()
    except ToolFailed:
        raise
    except eng.RGBAlignCancelled:
        raise ToolFailed("Cancelled.")
    except Exception as e:      # e.g. "Too few stars to align Red to Green."
        raise ToolFailed(str(e))


core.resolve_params = resolve_params


def step_name(p: dict, masked: bool) -> str:
    return "RGB Align"


def _run_without_gui(doc, p: dict, ctx) -> None:
    """The same steps as rgbalign.run_rgb_align_headless when there is no Qt at all:
    no status bar, no worker thread, and a failure is raised instead of shown in a box."""
    from setiastro.saspro.ops.apply_result import apply_result
    model = str(p.get("model", "edge")).lower()
    sep_sigma = float(p.get("sep_sigma", 3.0))
    img = np.asarray(doc.image)
    out = core(img, {"model": model if model != "edge" else "edge-sep", "sep_sigma": sep_sigma}, ToolContext())
    params = {"model": model, "sep_sigma": sep_sigma}
    if hasattr(doc, "apply_edit"):
        apply_result(doc, out, spec=SPEC, params=resolve_params(params), masked=False,
                     metadata={"step_name": "RGB Align"})
    else:
        doc.image = out


def _run(doc, p, ctx) -> None:
    """Command-line entry: the output file is the aligned image, edited in place."""
    from setiastro.saspro.process_cli import _need_colour
    _need_colour(doc, "RGB Align")
    p = dict(p)
    p["new_doc"] = False
    import sys
    if sys.modules.get("PyQt6.QtCore") is None:      # no Qt loaded: nothing to show a box or run a loop with
        try:
            import PyQt6.QtCore  # noqa: F401
        except ImportError:
            _run_without_gui(doc, p, ctx)
            return
    from setiastro.saspro.rgbalign import run_rgb_align_headless
    run_rgb_align_headless(ctx.main, doc, p, raise_errors=getattr(ctx, "raise_errors", False))


SPEC = DECL.bind(core=core, step_name=step_name, run=_run)
