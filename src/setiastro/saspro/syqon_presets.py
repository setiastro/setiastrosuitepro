# src/setiastro/saspro/syqon_presets.py
"""
SyQon presets, old and new, as SyQon Studio presets.

SyQon discontinued its standalone models (the Nadir / Axiom, Prism and Parallax
files SASpro used to run itself) and its standalone Starless program. Every
SyQon model now runs through SyQon Studio. Shortcuts, workflows, bundles and
scripts saved before that still carry the old settings; studio_preset() turns
them into the matching Studio ones, so they keep running unchanged.

No Qt and no heavy imports here: shortcuts.py and the scripting commands read
this module.
"""
from __future__ import annotations

# SyQon Tools' factory settings, by preset key (the Studio page's own).
STUDIO_DEFAULTS = {
    "studio_model": "prism-essential",
    "studio_domain": "auto",
    "studio_tile": 512,
    "studio_overlap": 64,
    "studio_application": 1.0,
    "studio_px_family": "aesthetics",
    "studio_px_correct": True,
    "studio_px_reduce": True,
    "studio_px_reduce_level": 5,
    "studio_px_deblur": True,
    "studio_px_deblur_strength": 0.5,
    "studio_ax_stretch": "auto",
    "studio_ax_black": 0.0,
    "studio_ax_mid": 0.25,
    "studio_ax_white": 1.0,
    "studio_ax_make_stars": True,
    "studio_dg_make_gradient": False,
    "studio_pl_amount": 50,
    "studio_pl_ultra": False,
    "studio_sr_scale": 2,
}

# What Studio's super resolution models can enlarge by (syqon-cli refuses others).
SR_SCALES = {"parallax-sr": (2, 3, 4, 5), "parallax-sr-planet": (2, 4, 5)}


def sr_scale(model: str, scale) -> int:
    """`scale` as the super resolution model can run it: the largest it has that
    is not above the one asked for."""
    allowed = SR_SCALES.get(str(model), SR_SCALES["parallax-sr"])
    want = _int(scale, allowed[0], allowed[-1], allowed[0])
    return max(s for s in allowed if s <= want)

# Free with a signed-in Studio account, so it runs for everyone.
AXIOM_FREE = "axiom-mini"

# The old tool families -> (the prefix their settings carried, the Studio model
# a preset that names none of its own gets).
_OLD_FAMILIES = {
    "denoise": ("prism_", "prism-essential"),
    "sharpening": ("parallax_", "parallax"),
    "starless": ("starless_", AXIOM_FREE),
}


def _int(v, lo: int, hi: int, default: int) -> int:
    try:
        return max(lo, min(hi, int(float(v))))
    except (TypeError, ValueError):
        return default


def _float(v, lo: float, hi: float, default: float) -> float:
    try:
        return max(lo, min(hi, float(v)))
    except (TypeError, ValueError):
        return default


def studio_preset(preset: dict | None, *, family: str = "") -> dict:
    """
    `preset` as a SyQon Studio preset: {"family": "studio", studio_...}. Only
    settings the preset holds are returned, so opening a window with the result
    leaves the user's other settings alone; runs fill the rest from
    STUDIO_DEFAULTS.

    `family` is what a preset without one is about: "starless" for Remove Stars
    (its SyQon presets never named a family). An empty result (no
    "studio_model") means the preset said nothing about what to run.

    Old settings win over studio_ ones in the same preset: the old preset editor
    saved every family's settings at once, so a Denoise preset also holds
    untouched Studio defaults.
    """
    p = dict(preset or {})
    out = {k: v for k, v in p.items() if str(k).startswith("studio_")}
    out["family"] = "studio"

    fam = str(p.get("family") or family or "").strip().lower()
    if fam not in _OLD_FAMILIES:
        return out
    prefix, fallback = _OLD_FAMILIES[fam]

    def old(key):
        """An old setting, under its preset name or the plain one scripts and
        Remove Stars used; None when the preset has neither."""
        v = p.get(prefix + key)
        return p.get(key) if v is None else v

    kind = str(old("model_kind") or "").strip().lower()
    model = str(out.get("studio_model") or "")
    if not model.startswith(fallback.split("-")[0]):
        model = fallback                # a Studio default of another family
    if fam == "denoise" and kind:
        # Prism Mini is Studio's Prism Essential; Prism Deep gets the first of
        # Studio's Prism Deep models.
        model = "prism-advanced" if "deep" in kind else "prism-essential"
    elif fam == "starless" and (kind or p.get("engine_mode")):
        # Nadir gets Axiom Mini, which every signed-in account has; the Axiom V2 /
        # V3 files and the standalone program get today's Axiom.
        cli = str(p.get("engine_mode") or "").strip().lower() in ("standalone_cli", "cli", "standalone")
        model = "axiom" if (cli or "axiom" in kind or kind == "v3") else AXIOM_FREE
    out["studio_model"] = model

    if fam in ("denoise", "sharpening"):
        if old("tile_size") is not None:
            out["studio_tile"] = _int(old("tile_size"), 256, 2048, 512)
        if old("overlap") is not None:
            out["studio_overlap"] = _int(old("overlap"), 0, 512, 64)

    if fam == "denoise":
        if old("strength") is not None:
            out["studio_application"] = _float(old("strength"), 0.0, 1.0, 1.0)
    elif fam == "sharpening":
        if old("mode") is not None:
            out["studio_px_family"] = ("classic" if str(old("mode")).strip().lower() == "classic"
                                       else "aesthetics")
        if old("correct") is not None:
            out["studio_px_correct"] = bool(old("correct"))
        if old("star_level") is not None:
            level = _int(old("star_level"), 0, 10, 5)
            out["studio_px_reduce"] = level > 0
            out["studio_px_reduce_level"] = level
        if old("sharpen_alpha") is not None:
            alpha = _float(old("sharpen_alpha"), 0.0, 1.0, 0.5)     # the old range went to 2
            out["studio_px_deblur"] = alpha > 0.0
            out["studio_px_deblur_strength"] = alpha
    else:
        if old("use_mtf") is not None:
            # Off meant "already stretched".
            out["studio_ax_stretch"] = "auto" if old("use_mtf") else "identity"
        if old("make_stars") is not None:
            out["studio_ax_make_stars"] = bool(old("make_stars"))
    return out
