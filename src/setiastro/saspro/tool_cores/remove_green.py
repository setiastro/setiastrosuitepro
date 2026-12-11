# src/setiastro/saspro/tool_cores/remove_green.py
"""
Remove Green (SCNR) as a function: float RGB image in, float image out.

The dialog, the command line, shortcuts and drops all end up here. Needs no
widget and no QApplication.
"""
from __future__ import annotations

import numpy as np

from setiastro.saspro.ops.tool_registry import Param, ToolContext, ToolFailed, ToolSpec, register

from setiastro.saspro.tool_specs.remove_green import DECL, PARAMS   # noqa: E402  (the declaration; no heavy imports)

# English labels (the dialog keeps the translatable copies).
MODE_LABELS = {"avg": "Average of other two", "max": "Max of other two", "min": "Min of other two"}
CHANNEL_LABELS = {"R": "Red", "G": "Green", "B": "Blue", "C": "Cyan", "M": "Magenta", "Y": "Yellow"}

_CHANNEL_INDEX = {"R": 0, "G": 1, "B": 2}
# CMY channels are just RGB SCNR applied in inverted space:
#   Cyan = inverted Red, Magenta = inverted Green, Yellow = inverted Blue
CMY_TO_RGB = {"C": "R", "M": "G", "Y": "B"}
VALID_CHANNELS = ("R", "G", "B", "C", "M", "Y")


def compute_neutral(r: np.ndarray, b: np.ndarray, mode: str) -> np.ndarray:
    if mode == "max":
        return np.maximum(r, b)
    elif mode == "min":
        return np.minimum(r, b)
    return (r + b) * 0.5      # default "avg"


def apply_scnr_rgb(rgb: np.ndarray, amount: float, mode: str = "avg",
                   preserve_lightness: bool = True, channel: str = "G",
                   stats: dict | None = None) -> np.ndarray:
    """
    SCNR channel suppression (default target: Green):
      C' = C - amount * max(0, C - neutral)
    where C is the target channel and neutral is avg/max/min of the OTHER
    two channels, per `mode`.

    If preserve_lightness=True:
      compute per-pixel scale s = Y_before / Y_after (Rec.709 luma),
      cap s so that no channel exceeds 1.0, and multiply ALL channels by s.
    """
    rgb = np.clip(rgb.astype(np.float32, copy=False), 0.0, 1.0)
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]

    ch = (channel or "G").upper()
    if ch not in VALID_CHANNELS:
        ch = "G"

    # For CMY targets: invert -> suppress complementary RGB channel -> invert back
    inverted = ch in CMY_TO_RGB
    if inverted:
        rgb_work = 1.0 - rgb
        eff_ch = CMY_TO_RGB[ch]
    else:
        rgb_work = rgb
        eff_ch = ch

    ci = _CHANNEL_INDEX[eff_ch]
    others = [i for i in (0, 1, 2) if i != ci]
    A = rgb_work[..., others[0]]
    Bc = rgb_work[..., others[1]]
    C = rgb_work[..., ci]

    neutral = compute_neutral(A, Bc, mode)
    excess = np.maximum(0.0, C - neutral)
    if stats is not None:
        # pixels whose target channel sits above neutral, i.e. the ones changed
        stats["n_above"] = int(np.count_nonzero(excess > 0.0))
        stats["n_px"] = int(excess.size)
    C_new = np.clip(C - float(np.clip(amount, 0.0, 1.0)) * excess, 0.0, 1.0)

    out = rgb_work.astype(np.float32, copy=True)
    out[..., ci] = C_new

    if inverted:
        out = np.clip(1.0 - out, 0.0, 1.0)

    if not preserve_lightness:
        return out

    # ---- preserve perceived lightness (scale ALL channels equally) ----
    wR, wG, wB = 0.2126, 0.7152, 0.0722
    Y_before = wR * R + wG * G + wB * B
    Y_after = wR * out[..., 0] + wG * out[..., 1] + wB * out[..., 2]

    eps = 1e-8
    scale = Y_before / np.maximum(Y_after, eps)

    # highlight safety: prevent any channel from exceeding 1.0 after scaling
    maxc = np.max(out, axis=2)
    cap = np.where(maxc > 0.0, 1.0 / np.maximum(maxc, eps), 1.0)
    scale = np.minimum(scale, cap)

    return np.clip(out * scale[..., None], 0.0, 1.0)


def resolve_params(preset: dict | None) -> dict:
    """
    The full parameter set a preset means. Accepts the legacy key aliases the
    shortcuts used. The amount is not rounded: the headless path never did.
    """
    p = dict(preset or {})
    amt = float(p.get("amount", p.get("strength", p.get("value", 1.0))))
    mode = str(p.get("mode", p.get("neutral_mode", "avg"))).lower()
    if mode not in ("avg", "max", "min"):
        mode = "avg"
    ch = str(p.get("channel", p.get("target_channel", "G"))).upper()
    if ch not in VALID_CHANNELS:
        ch = "G"
    return dict(
        amount=float(max(0.0, min(1.0, amt))),
        mode=mode,
        preserve_lightness=bool(p.get("preserve_lightness", p.get("preserve", True))),
        channel=ch,
    )


def core(image: np.ndarray, preset: dict, tc: ToolContext) -> np.ndarray:
    a = np.asarray(image)
    if not (a.ndim == 3 and a.shape[2] >= 3):
        raise ToolFailed("Remove Green needs a colour image; this one is mono")
    p = resolve_params(preset)
    stats: dict = {}
    processed = apply_scnr_rgb(a[..., :3].astype(np.float32, copy=False), p["amount"], mode=p["mode"],
                               preserve_lightness=p["preserve_lightness"], channel=p["channel"],
                               stats=stats)
    tc.info["stats"] = stats
    if a.shape[2] > 3:       # keep any extra channels (alpha)
        out = a.astype(np.float32, copy=True)
        out[..., :3] = processed
        return out
    return processed


core.resolve_params = resolve_params


def step_name(p: dict, masked: bool) -> str:
    p = resolve_params(p)
    return f"SCNR (Remove {CHANNEL_LABELS[p['channel']]})"


def edit_metadata(p: dict, masked: bool, out, tc=None) -> dict:
    """What the old apply always recorded beside the step name."""
    p = resolve_params(p)
    return {
        "remove_green": {
            "amount": p["amount"], "mode": p["mode"],
            "preserve_lightness": p["preserve_lightness"],
            "mode_label": MODE_LABELS[p["mode"]],
            "channel": p["channel"], "channel_label": CHANNEL_LABELS[p["channel"]],
        },
        "bit_depth": "32-bit floating point",
        "is_mono": (out.ndim == 2),
    }


def describe(p: dict, tc: ToolContext, masked: bool) -> None:
    """Process-console lines for one Apply (the console lives with the dialog module)."""
    from setiastro.saspro.console_lines import _describe_scnr
    p = resolve_params(p)
    _describe_scnr(p["channel"], p["amount"], p["mode"], p["preserve_lightness"],
                   tc.info.get("stats", {}), masked)


def _run(doc, p, ctx) -> None:
    """Command line and shortcuts: the mask is read and resized as this tool always did."""
    from setiastro.saspro.tool_cores._doc_mask import run_core_with_legacy_mask
    run_core_with_legacy_mask(SPEC, doc, p, ctx, main=getattr(ctx, "main", None), resize=True)


SPEC = DECL.bind(core=core, step_name=step_name, describe=describe, edit_metadata=edit_metadata, run=_run)
