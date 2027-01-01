# ops/commands.py
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


# -----------------------------------------------------------------------------
# Preset / Command metadata models
# -----------------------------------------------------------------------------

@dataclass
class PresetSpec:
    """
    Describes one preset key for a command.
    """
    key: str
    type: str                    # "float" | "int" | "bool" | "str" | "enum" | "dict" | "list"
    default: Any = None
    min: float | None = None
    max: float | None = None
    enum: list[str] | None = None

    # prefer desc, but accept help= for backward-compat
    desc: str = ""               # human description
    help: str = ""               # DEPRECATED alias for desc

    optional: bool = True        # if False, UI/docs treat as required

    def __post_init__(self):
        if (not self.desc) and self.help:
            self.desc = self.help


@dataclass
class CommandSpec:
    """
    One command in SASpro.
    """
    id: str

    # prefer name/notes, but accept title/summary
    name: str = ""
    notes: str = ""

    title: str = ""              # DEPRECATED alias for name
    summary: str = ""            # DEPRECATED alias for notes

    group: str = "General"

    # how scripts should call it (preferred)
    call_style: str = "ctx.run_command"   # or "direct_import"

    # Optional: lazy callable import for headless apply
    # Use either import_path+callable_name OR ui_method/headless_method names.
    import_path: str | None = None        # e.g. "pro.whitebalance"
    callable_name: str | None = None      # e.g. "apply_white_balance_to_doc"

    # If command is handled by AstroSuiteProMainWindow methods:
    ui_method: str | None = None          # e.g. "_open_wavescale_hdr"
    headless_method: str | None = None    # e.g. "_apply_star_stretch_preset_to_doc"

    replay_apply_name: str | None = None

    presets: list[PresetSpec] = field(default_factory=list)

    examples: list[str] = field(default_factory=list)
    aliases: list[str] = field(default_factory=list)

    supports_mono: bool = True
    supports_rgb: bool = True
    supports_linear: bool = True
    supports_nonlinear: bool = True

    def __post_init__(self):
        # allow old style title/summary usage
        if not self.name and self.title:
            self.name = self.title
        if not self.notes and self.summary:
            self.notes = self.summary


# -----------------------------------------------------------------------------
# Registry container + helpers
# -----------------------------------------------------------------------------

COMMAND_REGISTRY: Dict[str, CommandSpec] = {}


def register(spec: CommandSpec) -> CommandSpec:
    COMMAND_REGISTRY[spec.id] = spec
    return spec


# -----------------------------------------------------------------------------
# CID normalization + aliases  (lifted from _cid_norm)
# -----------------------------------------------------------------------------

ALIASES: Dict[str, str] = {
    # geometry short ↔ long ids
    "flip_horizontal": "geom_flip_horizontal",
    "geom_flip_h": "geom_flip_horizontal",
    "geom_flip_horizontal": "geom_flip_horizontal",

    "flip_vertical": "geom_flip_vertical",
    "geom_flip_v": "geom_flip_vertical",
    "geom_rotate_clockwise": "geom_rotate_clockwise",
    "rotate_clockwise": "geom_rotate_clockwise",
    "geom_rot_cw": "geom_rotate_clockwise",

    "rotate_counterclockwise": "geom_rotate_counterclockwise",
    "geom_rot_ccw": "geom_rotate_counterclockwise",
    "geom_rotate_counterclockwise": "geom_rotate_counterclockwise",

    "rotate_180": "geom_rotate_180",
    "geom_rotate_180": "geom_rotate_180",

    "invert": "geom_invert",
    "geom_invert": "geom_invert",

    "rescale": "geom_rescale",
    "geom_rescale": "geom_rescale",

    # stretches / gradients
    "ghs": "ghs",
    "hyperbolic_stretch": "ghs",
    "universal_hyperbolic_stretch": "ghs",

    "abe": "abe",
    "automatic_background_extraction": "abe",
    "srgc": "srgc",
    "survey_gradient": "srgc",

    "graxpert": "graxpert",
    "grax": "graxpert",
    "remove_gradient_graxpert": "graxpert",

    # star removal
    "remove_stars": "remove_stars",
    "star_removal": "remove_stars",
    "starnet": "remove_stars",
    "darkstar": "remove_stars",

    # AI tools  ✅ FIXED
    "aberrationai": "aberration_ai",
    "aberration_ai": "aberration_ai",   # explicit canonical alias
    "aberration": "aberration_ai",
    "ai_aberration": "aberration_ai",

    "cosmic": "cosmic_clarity",
    "cosmicclarity": "cosmic_clarity",
    "cosmic_clarity": "cosmic_clarity",

    # misc
    "crop": "crop",
    "geom_crop": "crop",

    "wavescale_hdr": "wavescale_hdr",
    "wavescalehdr": "wavescale_hdr",
    "wavescale": "wavescale_hdr",

    "wavescale_dark_enhance": "wavescale_dark_enhance",
    "wavescale_dark_enhancer": "wavescale_dark_enhance",
    "wsde": "wavescale_dark_enhance",
    "dark_enhancer": "wavescale_dark_enhance",

    "halobgon": "halo_b_gon",
    "halo_reduction": "halo_b_gon",

    "star_alignment": "star_align",
    "align_stars": "star_align",
    "align": "star_align",

    # SyQon
    "prism": "syqon_prism",
    "syqon_prism": "syqon_prism",
    "syqon_denoise": "syqon_prism",
    "prism_denoise": "syqon_prism",

    "syqon_starless": "syqon_starless",
    "axiom": "syqon_starless",
    "syqon_axiom": "syqon_starless",
    "nadir": "syqon_starless",
    "starless_syqon": "syqon_starless",

    "convo": "convo",
    "convolution": "convo",
    "deconvolution": "convo",
    "convo_deconvo": "convo",

    # Narrowband channel extractor
    "nbextract": "nbextract",
    "nb_extract": "nbextract",
    "narrowband_extract": "nbextract",
    "narrowband_channel_extractor": "nbextract",
    "extract_narrowband": "nbextract",
    "nbx": "nbextract",

    # Spectrophotometric colour calibration
    "sfcc": "sfcc",
    "spcc": "sfcc",
    "sssc": "sssc",

    "export_fits": "export_fits",
    "export fits": "export_fits",
    "save_fits": "export_fits",

    "plate_solve": "plate_solve",
    "plate solve": "plate_solve",
    "platesolve": "plate_solve",

    "banding": "banding_blaster",
    "banding blaster": "banding_blaster",
    "banding_reduction": "banding_blaster",
}


def normalize_cid(cid: str | None) -> str:
    c = (cid or "").strip().lower()
    return ALIASES.get(c, c)


def get_spec(cid: str | None) -> CommandSpec | None:
    spec = COMMAND_REGISTRY.get(normalize_cid(cid))
    if spec is None and cid:
        # The aliases each CommandSpec lists (and help shows), e.g. "statstretch".
        c = cid.strip().lower()
        for s in COMMAND_REGISTRY.values():
            if any(c == a.strip().lower() for a in s.aliases):
                return s
    return spec


def list_commands() -> Dict[str, str]:
    return {cid: spec.name for cid, spec in COMMAND_REGISTRY.items()}


# -----------------------------------------------------------------------------
# Registry population (starter set)
# -----------------------------------------------------------------------------

register(CommandSpec(
    id="export_fits",
    name="Export FITS",
    group="File",
    ui_method="_open_export_fits",
    headless_method="_apply_export_fits_to_doc",
    notes=(
        "Export the current view as a .fits file into a chosen output folder. "
        "Designed as a Function Bundle step for batch saving. "
        "Preset: out_dir (folder) and overwrite (bool, default True). "
        "Does not change the in-memory document path."
    ),
    presets=[
        PresetSpec("out_dir", "str", default="",
                   desc="Destination folder for the .fits files.", optional=False),
        PresetSpec("overwrite", "bool", default=True,
                   desc="Overwrite an existing file with the same name."),
    ],
    aliases=["export fits", "save_fits", "save as fits"],
    examples=[
        "ctx.run_command('export_fits', {'out_dir': r'D:/export', 'overwrite': True})",
    ],
    supports_mono=True,
    supports_rgb=True,
    supports_linear=True,
    supports_nonlinear=True,
))

register(CommandSpec(
    id="plate_solve",
    name="Plate Solver",
    group="Star",
    ui_method="_open_plate_solver",
    headless_method="_apply_plate_solve_to_doc",
    notes=(
        "Solve WCS/SIP for a view. Usable as a Function Bundle step and by "
        "dropping a shortcut on a View Bundle. "
        "Preset: seed_mode, ra/dec/scale, radius, FOV, solver."
    ),
    presets=[
        PresetSpec("seed_mode", "enum", default="auto",
                   enum=["auto", "manual", "none"],
                   desc="Header seed, manual RA/Dec/scale, or blind."),
        PresetSpec("ra", "str", default="",
                   desc="Manual RA as text: '22:32:14' / '22h32m14s' (hours), "
                        "'10.68°' / '10.68d' (degrees). A bare number <= 24 is "
                        "read as HOURS; use ra_deg for decimal degrees."),
        PresetSpec("ra_deg", "float", default=None,
                   desc="Manual RA in decimal degrees (FITS RA/CRVAL1 units). "
                        "Overrides 'ra'."),
        PresetSpec("ra_hours", "float", default=None,
                   desc="Manual RA in decimal hours. Overrides 'ra'."),
        PresetSpec("dec", "str", default="",
                   desc="Manual Dec: '+40:42:43', '+40d42m43s' or decimal degrees."),
        PresetSpec("dec_deg", "float", default=None,
                   desc="Manual Dec in decimal degrees. Overrides 'dec'."),
        PresetSpec("scale", "float", default=None, desc="Pixel scale in arcsec/pixel."),
        PresetSpec("radius_mode", "enum", default="auto",
                   enum=["auto", "value"], desc="ASTAP search radius mode."),
        PresetSpec("radius_value", "float", default=5.0, desc="Search radius in degrees."),
        PresetSpec("fov_mode", "enum", default="compute",
                   enum=["compute", "auto", "value"], desc="ASTAP FOV mode."),
        PresetSpec("fov_value", "float", default=0.0, desc="FOV in degrees."),
        PresetSpec("solver", "enum", default="both",
                   enum=["both", "gaia_only", "astap_only", "astrometry_only"],
                   desc="Which solver chain to run."),
    ],
    aliases=["plate solve", "platesolve"],
    examples=[
        "ctx.run_command('plate_solve', {'seed_mode': 'auto', 'solver': 'both'})",
    ],
    supports_mono=True,
    supports_rgb=True,
    supports_linear=True,
    supports_nonlinear=True,
))

# Bundles
register(CommandSpec(
    id="function_bundle",
    title="Function Bundle",
    group="Bundles",
    summary=(
        "Runs a sequence of steps from a saved Function Bundle or an inline "
        "steps list. "
        "Config: name/bundle_name='Bundle Name' OR steps=[...], "
        "optional targets, inherit_target."
    ),
    call_style="ctx.run_command",
    import_path="setiastro.saspro.function_bundle",          # <── important
    callable_name="run_function_bundle_command",# <── important
    notes=(
        "Use this command from scripts to run a saved Function Bundle or an "
        "inline list of steps.\n\n"
        "- For saved bundles, specify `bundle_name` (or `name`).\n"
        "- `inherit_target=True` forwards the current target (active view / ROI) "
        "into each step.\n"
        "- This is the same mechanism used by the bundled 'Run Function Bundle…' script."
    ),
    presets=[
        PresetSpec(
            key="bundle_name",
            type="str",
            desc="Name of the saved Function Bundle to run (same as shown in the Function Bundles dialog).",
            optional=True,
        ),
        PresetSpec(
            key="name",
            type="str",
            desc="Alias of `bundle_name` for backward compatibility.",
            optional=True,
        ),
        PresetSpec(
            key="steps",
            type="list",
            desc="Inline steps list (advanced). If given, this is used instead of a saved bundle.",
            optional=True,
        ),
        PresetSpec(
            key="inherit_target",
            type="bool",
            default=True,
            desc="If True, each step runs on the same target (active view / ROI) as the bundle call.",
            optional=True,
        ),
        PresetSpec(
            key="target",
            type="dict",
            desc="Optional explicit target override (advanced; normally you just let inherit_target=True).",
            optional=True,
        ),
    ],
    examples=[
        # Mirrors your run_function_bundle.py config, but simplified
        "def run(ctx):\n"
        "    cfg = {\n"
        "        'bundle_name': 'PreProcess',  # name from Function Bundles dialog\n"
        "        'inherit_target': True,\n"
        "    }\n"
        "    ctx.run_command('function_bundle', cfg)\n",

        # Inline steps example (for power users)
        "def run(ctx):\n"
        "    steps = [\n"
        "        {'id': 'stat_stretch', 'preset': {'target_median': 0.25}},\n"
        "        {'id': 'remove_green', 'preset': {'amount': 0.6}},\n"
        "    ]\n"
        "    ctx.run_command('function_bundle', {\n"
        "        'steps': steps,\n"
        "        'inherit_target': True,\n"
        "    })\n",
    ],
))


register(CommandSpec(
    id="bundle",
    title="Bundle Exec",
    group="Bundles",
    summary="Internal bundle runner. steps=[...], targets='all_open'|[doc_ptrs], stop_on_error.",
    call_style="ctx.run_command",
    import_path="setiastro.saspro.function_bundle",
    callable_name="run_function_bundle_command",
))


# ---------------- Stretches / tone ----------------

register(CommandSpec(
    id="stat_stretch",
    title="Statistical Stretch",
    group="Stretch",
    summary=(
        "Stretch linear data to a target median using Statistical Stretch. "
        "Supports linked/unlinked color stretch, optional normalization, "
        "and optional curves boost."
    ),
    headless_method="_apply_stat_stretch_preset_to_doc",
    ui_method="_open_statistical_stretch_with_preset",
    presets=[
        PresetSpec(
            key="target_median",
            type="float",
            default=0.25,
            min=0.001, max=0.99,
            help="Target median after stretch. Typical values 0.20–0.30."
        ),
        PresetSpec(
            key="linked",
            type="bool",
            default=False,
            help="If True, stretch RGB channels together (linked). If False, unlinked."
        ),
        PresetSpec(
            key="normalize",
            type="bool",
            default=False,
            help="If True, normalize channels/whitepoint after stretch."
        ),
        PresetSpec(
            key="apply_curves",
            type="bool",
            default=False,
            help="If True, apply the optional curves adjustment pass."
        ),
        PresetSpec(
            key="curves_boost",
            type="float",
            default=0.2,
            min=0.0, max=1.0,
            help="Curves boost strength in [0,1]. Only used if apply_curves=True."
        ),
        PresetSpec(
            key="match_mode",
            type="enum",
            default="off",
            enum=["off", "background", "statistics"],
            help="Match the result to match_reference: 'background' stretches with the other settings, then "
                 "moves the sky onto the reference's sky; 'statistics' solves the whole stretch from the "
                 "reference's brightness percentiles (of the other settings only linked is used)."
        ),
        PresetSpec(
            key="match_reference",
            type="str",
            default="",
            help="The already stretched picture to match: the name of an open view, or an image file."
        ),
    ],
    examples=[
        "ctx.run_command('stat_stretch', {'target_median': 0.25, 'linked': True})",
        "ctx.run_command('stat_stretch', {'match_mode': 'background', 'match_reference': 'Ha'})",
        "ctx.run_command('stat_stretch', {'target_median': 0.22, 'linked': False, "
        "'normalize': False, 'apply_curves': True, 'curves_boost': 0.15})",
    ],
    aliases=["statistical_stretch", "statstretch"],
))

register(CommandSpec(
    id="halo_b_gon",
    name="Halo-B-Gon",
    group="Stars",
    notes=(
        "Reduce star halos: builds a lightness mask, darkens the halo "
        "region around stars and applies a matching curve. Same result as "
        "the Halo-B-Gon dialog and its shortcuts."
    ),
    headless_method="_apply_halobgon_preset_to_doc",
    ui_method="_open_halo_b_gon",
    presets=[
        PresetSpec("reduction", "int", default=0, min=0, max=3,
                   desc="Reduction amount: 0=Extra Low, 1=Low, 2=Medium, 3=High."),
        PresetSpec("linear", "bool", default=False,
                   desc="True for linear (unstretched) data: works in a "
                        "gamma domain so the mask sees the halos."),
    ],
    examples=[
        "ctx.run_command('halo_b_gon', {'reduction': 1})",
        "ctx.run_command('halo_b_gon', {'reduction': 2, 'linear': True})",
    ],
    aliases=["halobgon", "halo_reduction"],
))

register(CommandSpec(
    id="star_stretch",
    name="Star Stretch",
    group="Stretch",
    ui_method="_open_star_stretch_with_preset",
    headless_method="_apply_star_stretch_preset_to_doc",
    summary=(
        "Stretches stars on linear data using your Star Stretch kernel. "
        "Supports optional color boost and SCNR green neutralization."
    ),
    presets=[
        PresetSpec(
            key="stretch_factor",
            type="float",
            default=5.0,
            min=0.0,
            max=8.0,
            desc="Star stretch strength. Typical range: 3–6. (Aliases: stretch_amount, amount)"
        ),
        PresetSpec(
            key="color_boost",
            type="float",
            default=1.0,
            min=0.0,
            max=2.0,
            desc="Color saturation boost multiplier. 1.0 = no change. (Alias: saturation)"
        ),
        PresetSpec(
            key="scnr_green",
            type="bool",
            default=False,
            desc="If True, apply SCNR-like green neutralization. (Alias: scnr)"
        ),
    ],
    aliases=[
        "starstretch",
        "stretch_stars",
    ],
    examples=[
        "ctx.run_command('star_stretch', {'stretch_factor': 5.0})",
        "ctx.run_command('star_stretch', {'stretch_factor': 4.2, 'color_boost': 1.3})",
        "ctx.run_command('star_stretch', {'amount': 5.5, 'saturation': 1.15, 'scnr': True})",
    ],
    supports_mono=True,     # your headless path supports mono via temp RGB + collapse
    supports_rgb=True,
    supports_linear=True,
    supports_nonlinear=False,  # star stretch is intended for star images / linear use
))


register(CommandSpec(
    id="ghs",
    name="Generalized Hyperbolic Stretch",
    group="Stretch",
    import_path="setiastro.saspro.ghs_preset",
    callable_name="apply_ghs_via_preset",
    ui_method="open_ghs_with_preset",
    summary=(
        "Universal / Generalized Hyperbolic Stretch. Builds a monotone control curve from "
        "alpha/beta/gamma with a pivot symmetry point and optional LP/HP protection. "
        "Applies to K (brightness) or individual RGB channels, with active-mask blending."
    ),
    presets=[
        PresetSpec(
            key="alpha",
            type="float",
            default=1.0,
            min=0.02,
            max=10.0,
            desc=(
                "Hyperbolic alpha (controls left/right curve rolloff). "
                "Dialog slider stores alpha*50. Range ≈0.02–10."
            )
        ),
        PresetSpec(
            key="beta",
            type="float",
            default=1.0,
            min=0.02,
            max=10.0,
            desc=(
                "Hyperbolic beta (asymmetry between shadows/highlights). "
                "Dialog slider stores beta*50. Range ≈0.02–10."
            )
        ),
        PresetSpec(
            key="gamma",
            type="float",
            default=1.0,
            min=0.01,
            max=5.0,
            desc=(
                "Gamma lift after hyperbolic mapping. "
                "Dialog slider stores gamma*100. Range ≈0.01–5."
            )
        ),
        PresetSpec(
            key="pivot",
            type="float",
            default=0.5,
            min=0.0,
            max=1.0,
            desc=(
                "Symmetry / pivot point in normalized domain. "
                "0.5 is neutral midtone pivot."
            )
        ),
        PresetSpec(
            key="lp",
            type="float",
            default=0.0,
            min=0.0,
            max=1.0,
            desc=(
                "Low-protect (LP). Blends left side toward identity y=x. "
                "Dialog slider stores lp*360."
            )
        ),
        PresetSpec(
            key="hp",
            type="float",
            default=0.0,
            min=0.0,
            max=1.0,
            desc=(
                "High-protect (HP). Blends right side toward identity y=x. "
                "Dialog slider stores hp*360."
            )
        ),
        PresetSpec(
            key="channel",
            type="enum",
            default="K (Brightness)",
            enum=["K (Brightness)", "R", "G", "B"],
            desc=(
                "Target channel. 'K (Brightness)' applies to luminance/brightness. "
                "R/G/B apply to individual color channels. "
                "Aliases accepted: k, brightness, rgb, r, g, b."
            )
        ),
    ],
    aliases=[
        "hyperbolic_stretch",
        "universal_hyperbolic_stretch",
        "uhs",
    ],
    examples=[
        # gentle linked luminance stretch
        "ctx.run_command('ghs', {'alpha': 1.0, 'beta': 1.0, 'gamma': 1.0, 'pivot': 0.5})",
        # stronger contrast with protection
        "ctx.run_command('ghs', {'alpha': 2.2, 'beta': 1.4, 'gamma': 1.1, 'pivot': 0.45, 'lp': 0.10, 'hp': 0.20})",
        # per-channel tweak
        "ctx.run_command('ghs', {'alpha': 1.6, 'beta': 1.0, 'gamma': 0.95, 'pivot': 0.5, 'channel': 'R'})",
    ],
    supports_mono=True,       # K works on mono; RGB channels are ignored/treated safely by _apply_mode_any
    supports_rgb=True,
    supports_linear=True,
    supports_nonlinear=True,
))


register(CommandSpec(
    id="curves",
    title="Curves",
    group="Stretch",
    import_path="setiastro.saspro.curves_preset",
    callable_name="apply_curves_via_preset",
    ui_method="open_curves_with_preset",
    summary=(
        "Preset schema: {mode, shape, amount, points_norm?}. "
        "mode applies to K/R/G/B or Lab/LCh-style channels. "
        "shape selects a built-in curve unless shape='custom'. "
        "amount is 0..1 intensity for non-custom shapes. "
        "custom uses points_norm (normalized 0..1). "
        "Advanced: preset may also include points_scene/handles/control_points."
    ),
    presets=[
        PresetSpec(
            key="mode",
            type="enum",
            default="K (Brightness)",
            enum=[
                "K (Brightness)",
                "R", "G", "B",
                "L*", "a*", "b*",
                "Chroma",
                "Saturation",
            ],
            help=(
                "Channel/mode to apply curve to. "
                "Aliases accepted: k, brightness, rgb -> K (Brightness); "
                "lum/l/lab_l -> L*; lab_a -> a*; lab_b -> b*; "
                "chroma -> Chroma; sat/s -> Saturation."
            ),
        ),
        PresetSpec(
            key="shape",
            type="enum",
            default="linear",
            enum=[
                "linear",
                "s_mild",
                "s_med",
                "s_strong",
                "lift_shadows",
                "crush_shadows",
                "fade_blacks",
                "rolloff_highlights",
                "flatten",
                "custom",
            ],
            help=(
                "Built-in curve shape. "
                "If 'custom', provide points_norm (or points_scene/handles)."
            ),
        ),
        PresetSpec(
            key="amount",
            type="float",
            default=1.0,
            min=0.0,
            max=1.0,
            help=(
                "Intensity for built-in shapes (0..1); 1.0 is the strength the Curves "
                "dialog's Built-ins menu uses. Ignored when shape='custom'."
            ),
        ),
        PresetSpec(
            key="points_norm",
            type="dict",
            default=None,
            optional=True,
            help=(
                "For shape='custom': normalized control points "
                "as [[x,y], ...] with x,y in [0..1]. "
                "Example: [[0,0],[0.25,0.2],[0.5,0.5],[0.75,0.85],[1,1]]."
            ),
        ),
        PresetSpec(
            key="points_scene",
            type="dict",
            default=None,
            optional=True,
            help=(
                "Advanced custom curve in scene coords [[x,y],...], "
                "x,y in [0..360]. Synonyms accepted by engine: "
                "scene_points, handles, control_points."
            ),
        ),
    ],
    supports_mono=True,
    supports_rgb=True,
    supports_linear=True,
    supports_nonlinear=True,
))


# ---------------- Gradient / background ----------------

register(CommandSpec(
    id="abe",
    title="Automatic Background Extraction",
    group="Background",
    import_path="setiastro.saspro.abe_preset",
    callable_name="apply_abe_via_preset",
    ui_method="open_abe_with_preset",   # ✅ matches your pro/abe_preset.py
    summary=(
        "Automatic Background Extraction (headless). "
        "Runs abe_run() with polynomial degree + RBF option. "
        "Headless mode does NOT support exclusion polygons (exclusion_mask=None). "
        "If an active mask is present, blends result as m*out + (1-m)*src. "
        "Optional: create a separate background document."
    ),
    presets=[
        PresetSpec(
            key="degree",
            type="int",
            default=2,
            min=0, max=6,
            help=(
                "Polynomial degree for background model. "
                "0 = RBF-only (allowed in headless). "
                "Dialog range is 0–6."
            ),
        ),
        PresetSpec(
            key="samples",
            type="int",
            default=120,
            min=20, max=100000,
            help="Number of sample points used for background fitting.",
        ),
        PresetSpec(
            key="downsample",
            type="int",
            default=4,
            min=1, max=64,
            help="Downsample factor for analysis grid (higher = faster, coarser).",
        ),
        PresetSpec(
            key="patch",
            type="int",
            default=15,
            min=5, max=151,
            help="Patch size (px) for local background sampling.",
        ),
        PresetSpec(
            key="rbf",
            type="bool",
            default=True,
            help="If True, include RBF smoothing component in the model.",
        ),
        PresetSpec(
            key="rbf_smooth",
            type="float",
            default=1.0,
            min=0.0, max=1000.0,
            help=(
                "RBF smoothness. Dialog stores rbf_smooth*100, "
                "so 1.0 here corresponds to slider=100."
            ),
        ),
        PresetSpec(
            key="make_background_doc",
            type="bool",
            default=False,
            help="If True, also open a background-only document.",
        ),
    ],
    aliases=[
        "automatic_background_extraction",
        "background_extraction",
    ],
    examples=[
        "ctx.run_command('abe', {'degree': 2, 'samples': 120, 'downsample': 6, 'patch': 15})",
        "ctx.run_command('abe', {'degree': 0, 'rbf': True, 'rbf_smooth': 0.8})",
        "ctx.run_command('abe', {'degree': 3, 'samples': 250, 'make_background_doc': True})",
    ],
    supports_mono=True,
    supports_rgb=True,
    supports_linear=True,
    supports_nonlinear=True,
))
register(CommandSpec(
    id="srgc",
    title="Survey Reference Gradient Correction",
    group="Background",
    import_path="setiastro.saspro.srgc_preset",
    callable_name="apply_srgc_via_preset",
    ui_method="open_srgc_with_preset",
    summary=(
        "Removes the part of your background that the real sky does NOT "
        "explain. Fetches a reference image of this exact field from a "
        "published survey, models both backgrounds on the same sample "
        "points, fits B_target = a + b*B_reference robustly, and subtracts "
        "the residual. Real nebulosity survives because it is in the "
        "reference too and is absorbed by the b term. "
        "REQUIRES a plate solution and a network connection. The dual-scope "
        "option (your own wide frame as the reference) is interactive only "
        "-- a specific array in one session is not something a preset could "
        "resolve on a later run."
    ),
    presets=[
        PresetSpec(
            key="survey",
            type="str",
            default="NSNS visual continuum (north) — mono",
            help=(
                "Reference survey name, exactly as it appears in the dialog. "
                "Unknown names fall back to the default. Availability varies "
                "with what is reachable -- see the dialog note."
            ),
        ),
        PresetSpec(
            key="work_long_side",
            type="int",
            default=1024,
            min=256, max=4096,
            help=(
                "Long side of the grid the reference is fetched on and both "
                "backgrounds are modelled at. A gradient is low-frequency by "
                "definition, so larger is slower without being better."
            ),
        ),
        PresetSpec(
            key="degree",
            type="int",
            default=1,
            min=0, max=4,
            help=(
                "Polynomial degree for BOTH background models. Keep it low: a "
                "high-degree model on the target absorbs real structure before "
                "the reference can explain it, which defeats the tool."
            ),
        ),
        PresetSpec(
            key="rbf",
            type="bool",
            default=True,
            help="RBF refinement on both background models.",
        ),
        PresetSpec(
            key="samples",
            type="int",
            default=200,
            min=20, max=4000,
            help="Background sample points, shared by both models.",
        ),
        PresetSpec(
            key="patch",
            type="int",
            default=15,
            min=5, max=151,
            help="Patch size in work-grid pixels for each sample point.",
        ),
        PresetSpec(
            key="exclude",
            type="int",
            default=50,
            min=0, max=95,
            help=(
                "Percent of the SURVEY's brightest pixels that are off-limits "
                "to sampling. The survey decides, not your frame -- your "
                "gradient must not disqualify a location."
            ),
        ),
        PresetSpec(
            key="protect_k",
            type="float",
            default=3.0,
            min=0.5, max=20.0,
            help=(
                "Signal protection on the reference in MAD-sigma units, the "
                "same median + k*MAD threshold ADBE uses. LOWER protects more."
            ),
        ),
        PresetSpec(
            key="strength",
            type="int",
            default=100,
            min=0, max=150,
            help=(
                "Percent of the modelled gradient to subtract. Above 100% deliberately OVER-corrects: there is no physical reason to, but the model is an estimate and tilting past it is sometimes the quickest way to see whether the residual you are chasing is really the gradient."
            ),
        ),
    ],
    aliases=[
        "survey_gradient",
        "survey_reference_gradient_correction",
    ],
    examples=[
        "ctx.run_command('srgc', {})",
        "ctx.run_command('srgc', {'survey': 'DSS2 red (all sky) — mono'})",
        "ctx.run_command('srgc', {'degree': 2, 'samples': 300, 'strength': 80})",
    ],
    supports_mono=True,
    supports_rgb=True,
    supports_linear=True,
    supports_nonlinear=False,
))



register(CommandSpec(
    id="graxpert",
    title="GraXpert Gradient / Denoise",
    group="Background",
    import_path="setiastro.saspro.graxpert_preset",
    callable_name="run_graxpert_via_preset",
    # no ui_method here unless you want to open your optional preset dialog from drops
    # ui_method="open_graxpert_with_preset",  # (only if/when you add one)
    summary=(
        "GraXpert headless runner. "
        "op='background' runs background-extraction with smoothing. "
        "op='denoise' runs denoising with strength, optional ai_version, and batch_size. "
        "Uses GPU by default, but honors preset['gpu'] or saved QSettings graxpert/use_gpu. "
        "Writes temporary float32 TIFF and runs GraXpert CLI like SASv2."
    ),
    presets=[
        PresetSpec(
            key="op",
            type="enum",
            default="background",
            enum=["background", "denoise"],
            help=(
                "Operation mode. "
                "'background' = gradient removal (background-extraction). "
                "'denoise' = GraXpert denoising."
            ),
        ),

        # --- background mode ---
        PresetSpec(
            key="smoothing",
            type="float",
            default=0.10,
            min=0.0,
            max=1.0,
            optional=True,
            help=(
                "Background mode only: smoothing value (0..1). "
                "Ignored when op='denoise'."
            ),
        ),

        # --- denoise mode ---
        PresetSpec(
            key="strength",
            type="float",
            default=0.50,
            min=0.0,
            max=1.0,
            optional=True,
            help=(
                "Denoise mode only: denoise strength (0..1). "
                "Ignored when op='background'."
            ),
        ),
        PresetSpec(
            key="ai_version",
            type="str",
            default="",
            optional=True,
            help=(
                "Denoise mode only: explicit GraXpert AI model version "
                "(e.g. '3.0.2'). Blank/omitted uses latest/auto."
            ),
        ),
        PresetSpec(
            key="batch_size",
            type="int",
            default=None,
            min=1,
            max=64,
            optional=True,
            help=(
                "Denoise mode only: CLI batch size. "
                "If omitted, runner uses 4 when gpu=True else 1."
            ),
        ),

        # --- shared ---
        PresetSpec(
            key="gpu",
            type="bool",
            default=True,
            optional=True,
            help=(
                "Use GPU if available. "
                "If omitted, defaults from QSettings 'graxpert/use_gpu' "
                "(falls back to True)."
            ),
        ),

        # --- advanced / power-user ---
        PresetSpec(
            key="exe",
            type="str",
            default="",
            optional=True,
            help=(
                "Optional explicit path to GraXpert executable. "
                "If omitted, _resolve_graxpert_exec() is used."
            ),
        ),
    ],
    aliases=[
        "grax",
        "remove_gradient_graxpert",
        "graxpert_denoise",
        "graxpert_background",
    ],
    examples=[
        # gradient removal
        "ctx.run_command('graxpert', {'op': 'background', 'smoothing': 0.12})",
        # denoise auto-model, GPU
        "ctx.run_command('graxpert', {'op': 'denoise', 'strength': 0.45, 'gpu': True})",
        # denoise specific model, CPU, explicit batch size
        "ctx.run_command('graxpert', {'op': 'denoise', 'strength': 0.6, 'ai_version': '3.0.2', 'gpu': False, 'batch_size': 1})",
    ],
    supports_mono=True,
    supports_rgb=True,
    supports_linear=True,
    supports_nonlinear=True,
))


register(CommandSpec(
    id="background_neutral",
    name="Background Neutralization",
    group="Background",
    import_path="setiastro.saspro.backgroundneutral",
    callable_name="run_background_neutral_via_preset",
    summary=(
        "Neutralizes RGB background either automatically or using a user-specified "
        "normalized rectangle. Headless mode blends with active destination mask "
        "before committing."
    ),
    presets=[
        PresetSpec(
            key="mode",
            type="enum",
            default="auto",
            enum=["auto", "rect"],
            help=(
                "Neutralization mode. "
                "'auto' picks an automatic 50x50-ish dark background rect. "
                "'rect' uses rect_norm=[x,y,w,h] in normalized 0..1 coords."
            ),
            optional=True,
        ),
        PresetSpec(
            key="rect_norm",
            type="dict",
            default=None,
            optional=True,
            help=(
                "Required only if mode='rect'. "
                "Normalized rectangle [x0, y0, w, h], each in 0..1. "
                "Example: [0.10, 0.12, 0.20, 0.18]."
            ),
        ),
    ],
    aliases=[
        "background_neutralization",
        "neutralize_background",
        "bn",
    ],
    examples=[
        # auto (default)
        "ctx.run_command('background_neutral', {'mode': 'auto'})",
        # rect mode with normalized ROI
        "ctx.run_command('background_neutral', {'mode': 'rect', 'rect_norm': [0.1, 0.1, 0.2, 0.2]})",
        # mode omitted -> auto
        "ctx.run_command('background_neutral', {})",
    ],
    supports_mono=False,   # your headless code raises on non-RGB
    supports_rgb=True,
    supports_linear=True,
    supports_nonlinear=True,
))


# ---------------- Color / WB ----------------

register(CommandSpec(
    id="remove_green",
    name="Remove Green (SCNR)",
    group="Color",
    import_path="setiastro.saspro.remove_green",
    callable_name="apply_remove_green_preset_to_doc",
    ui_method="open_remove_green_dialog",
    summary=(
        "Suppresses excess green using an SCNR-style operation. "
        "Neutral comparator is derived from R/B using avg/max/min. "
        "Optionally preserves perceived lightness (Rec.709 luma) "
        "and blends with the active destination mask."
    ),
    presets=[
        PresetSpec(
            key="amount",
            type="float",
            default=1.0,
            min=0.0,
            max=1.0,
            desc=(
                "Strength of green suppression (0..1). "
                "Aliases accepted: strength, value."
            ),
        ),
        PresetSpec(
            key="mode",
            type="enum",
            default="avg",
            enum=["avg", "max", "min"],
            desc=(
                "Neutral mode for comparing green against R/B: "
                "avg = Average(R,B), max = Max(R,B), min = Min(R,B). "
                "Unknown values fall back to 'avg'."
            ),
        ),
        PresetSpec(
            key="preserve_lightness",
            type="bool",
            default=True,
            desc=(
                "If True, rescales all channels to preserve perceived "
                "lightness after green suppression (Rec.709 luma), "
                "with highlight safety."
            ),
        ),
    ],
    aliases=[
        "scnr",
        "remove_green_cast",
        "green_neutralize",
    ],
    examples=[
        "ctx.run_command('remove_green', {'amount': 1.0, 'mode': 'avg'})",
        "ctx.run_command('remove_green', {'amount': 0.7, 'mode': 'max'})",
        "ctx.run_command('remove_green', {'strength': 0.5, 'mode': 'min', 'preserve_lightness': False})",
    ],
    supports_mono=False,   # _ensure_rgb returns None on mono; headless becomes no-op
    supports_rgb=True,
    supports_linear=True,
    supports_nonlinear=True,
))


register(CommandSpec(
    id="white_balance",
    name="White Balance",
    group="Color",
    headless_method="_apply_white_balance_preset_to_doc",
    summary=(
        "White balance for RGB images. Modes: "
        "star (SEP-based), auto (grid/brightest region), manual (per-channel gains). "
        "Star mode falls back to Auto if detection fails."
    ),
    presets=[
        PresetSpec(
            key="mode",
            type="enum",
            default="star",
            enum=["star", "auto", "manual"],
            desc=(
                "White balance mode. "
                "'star' uses SEP star colors; "
                "'auto' uses headless auto WB; "
                "'manual' uses r/g/b gains."
            ),
        ),
        PresetSpec(
            key="threshold",
            type="float",
            default=50.0,
            min=1.0,
            max=200.0,
            optional=True,
            desc=(
                "Star mode: SEP detection threshold (sigma). "
                "Used only when auto_sigma is False. "
                "Higher = fewer/brighter stars."
            ),
        ),
        PresetSpec(
            key="auto_sigma",
            type="bool",
            default=True,
            optional=True,
            desc=(
                "Star mode: pick the threshold automatically, as the dialog's "
                "Auto sigma (waterfall) does: tries sigma 200, 100, 50, 25, 12, 8, 5, 3 "
                "and keeps the first that finds auto_sigma_min_stars stars. "
                "Set False to use 'threshold'."
            ),
        ),
        PresetSpec(
            key="auto_sigma_min_stars",
            type="int",
            default=1200,
            min=1,
            optional=True,
            desc="Star mode with auto_sigma: how many stars the waterfall stops at.",
        ),
        PresetSpec(
            key="use_color_matrix",
            type="bool",
            default=False,
            optional=True,
            desc=(
                "Star mode: Advanced Color Matrix WB, a 3x3 matrix solved from the "
                "stars that rotates their colors onto the blackbody locus. "
                "For broadband RGB; not for narrowband or duoband data."
            ),
        ),
        PresetSpec(
            key="matrix_strength",
            type="float",
            default=0.70,
            min=0.0,
            max=1.0,
            optional=True,
            desc=(
                "Star mode with use_color_matrix: rotation strength, "
                "0 = no rotation, 1 = full."
            ),
        ),
        PresetSpec(
            key="r_gain",
            type="float",
            default=1.0,
            min=0.5,
            max=2.0,
            optional=True,
            desc="Manual red gain (manual mode).",
        ),
        PresetSpec(
            key="g_gain",
            type="float",
            default=1.0,
            min=0.5,
            max=2.0,
            optional=True,
            desc="Manual green gain (manual mode).",
        ),
        PresetSpec(
            key="b_gain",
            type="float",
            default=1.0,
            min=0.5,
            max=2.0,
            optional=True,
            desc="Manual blue gain (manual mode).",
        ),
    ],
    examples=[
        "ctx.run_command('white_balance', {'mode': 'star'})",
        "ctx.run_command('white_balance', {'mode': 'star', 'auto_sigma': False, 'threshold': 45})",
        "ctx.run_command('white_balance', {'mode': 'star', 'use_color_matrix': True, 'matrix_strength': 0.7})",
        "ctx.run_command('white_balance', {'mode': 'auto'})",
        "ctx.run_command('white_balance', {'mode': 'manual', 'r_gain': 1.12, 'g_gain': 1.0, 'b_gain': 0.94})",
    ],
    supports_mono=False,
    supports_rgb=True,
    supports_linear=True,
    supports_nonlinear=True,
))


# ---------------- Luminance tools ----------------

register(CommandSpec(
    id="extract_luminance",
    name="Extract Luminance",
    group="Luminance",
    ui_method="_extract_luminance",                 # now accepts preset optionally
    headless_method="_apply_extract_luminance_preset_to_doc",
    summary=(
        "Replaces an RGB image with its luminance (mono), by a selectable method: "
        "Rec.709/601/2020, max, median, equal, or SNR-weighted. To keep the colour "
        "image, work on a copy."
    ),
    presets=[
        PresetSpec(
            key="mode",
            type="enum",
            default="rec709",
            enum=["rec709", "rec601", "rec2020", "max", "snr", "equal", "median"],
            desc=(
                "Luminance extraction method. "
                "Aliases accepted: method, luma_method, nb_max→max, snr_unequal→snr."
            ),
        ),
    ],
    supports_mono=False,
    supports_rgb=True,
    supports_linear=True,
    supports_nonlinear=True,
))


register(CommandSpec(
    id="recombine_luminance",
    name="Recombine Luminance",
    group="Luminance",
    import_path="setiastro.saspro.luminancerecombine",
    callable_name="run_recombine_luminance_via_preset",
    ui_method="_recombine_luminance_ui",
    notes=(
        "Replaces target RGB luminance using another open view (mono or RGB). "
        "Headless preset may specify the luminance source by title or doc_ptr; "
        "a named source that is not open is an error. If omitted, the first "
        "mono open image (else the first other one) is used. An active mask on "
        "the target limits the change to its white areas."
    ),
    presets=[
        # ---- luminance source selection ----
        PresetSpec(
            key="source_title",
            type="str",
            default=None,
            optional=True,
            desc=(
                "Title/name of the open document to use as luminance source. "
                "Matches subwindow title or doc.display_name()."
            ),
        ),
        PresetSpec(
            key="source_doc_ptr",
            type="int",
            default=None,
            optional=True,
            desc=(
                "Doc identity pointer (id(doc)) for luminance source. "
                "Useful for replay or scripts that stored doc_ptr."
            ),
        ),

        # ---- luminance compute method ----
        PresetSpec(
            key="method",
            type="str",
            default="rec709",
            desc=(
                "Luminance weighting profile. "
                "rec709/601/2020 use standard weights; "
                "max uses channel max (narrowband style); "
                "snr uses noise-weighted mean; "
                "equal is average RGB; "
                "median is per-pixel median; "
                "'sensor:<name>' keys (e.g. 'sensor:ZWO Seestar S30') use that "
                "sensor's weights, also for the recombine itself."
            ),
        ),

        # ---- optional explicit weights ----
        PresetSpec(
            key="weights",
            type="dict",
            default=None,
            optional=True,
            desc=(
                "Optional custom RGB weights as [wr,wg,wb]. "
                "Overrides method weights when provided."
            ),
        ),

        # ---- blend / protection ----
        PresetSpec(
            key="blend",
            type="float",
            default=1.0,
            min=0.0, max=1.0,
            desc="Blend factor. 1.0 = full replace, 0.0 = no change.",
        ),
        PresetSpec(
            key="soft_knee",
            type="float",
            default=0.0,
            min=0.0, max=1.0,
            desc=(
                "Highlight protection strength. "
                "0 = off, higher compresses extreme up-scaling."
            ),
        ),
        PresetSpec(
            key="pedestal",
            type="float",
            default=0.05,
            min=0.0, max=0.5,
            desc=(
                "Noise-floor pedestal: lifts both images by this much before "
                "recombining so near-zero shadows do not skew hue. 0 = pure "
                "linear scaling."
            ),
        ),
        PresetSpec(
            key="saturation_boost",
            type="float",
            default=0.0,
            min=-1.0, max=3.0,
            desc=(
                "Saturation change applied to the color image before the "
                "recombine. 0 = none, 1 = double, -1 = grayscale."
            ),
        ),
        PresetSpec(
            key="chrominance_nr_sigma",
            type="float",
            default=0.0,
            min=0.0, max=20.0,
            desc=(
                "Chrominance noise reduction before the recombine: Gaussian "
                "sigma in pixels on Cb/Cr only. 0 = off; typical 0.5-3."
            ),
        ),
    ],
    examples=[
        # simplest: auto-pick the first mono luminance view
        "ctx.run_command('recombine_luminance', {'method': 'rec709'})",
        # specify a source by title
        "ctx.run_command('recombine_luminance', {'source_title':'M33 — Luminance', 'method':'rec709'})",
        # narrowband / max-style source
        "ctx.run_command('recombine_luminance', {'source_title':'NB Stars', 'method':'max', 'blend':1.0})",
        # custom weights + mild highlight protection
        "ctx.run_command('recombine_luminance', {'weights':[0.2,0.7,0.1], 'soft_knee':0.15})",
        # the Advanced settings: saturation, chroma NR, pedestal
        "ctx.run_command('recombine_luminance', {'source_title':'Lum', 'saturation_boost':0.3, "
        "'chrominance_nr_sigma':1.5, 'pedestal':0.05})",
    ],
    supports_mono=False,
    supports_rgb=True,
    supports_linear=True,
    supports_nonlinear=True,
))

# ---------------- WaveScale family ----------------

register(CommandSpec(
    id="wavescale_hdr",
    name="WaveScale HDR",
    group="Contrast",
    import_path="setiastro.saspro.wavescale_hdr_preset",
    callable_name="run_wavescale_hdr_via_preset",
    ui_method="_open_wavescale_hdr",   # or whatever your main window uses
    summary=(
        "Wavelet-based HDR compression. Builds a luminance mask and compresses "
        "coarse scales to recover dynamic range. Mask gamma controls protection."
    ),
    presets=[
        PresetSpec(
            key="n_scales",
            type="int",
            default=5,
            min=2, max=10,
            desc="Number of wavelet scales. Typical 4–6."
        ),
        PresetSpec(
            key="compression_factor",
            type="float",
            default=1.5,
            min=0.10, max=5.00,
            desc="Coarse-scale compression strength. Higher = more HDR."
        ),
        PresetSpec(
            key="mask_gamma",
            type="float",
            default=5.0,
            min=0.10, max=10.00,
            desc="Gamma shaping for the luminance protection mask."
        ),
        PresetSpec(
            key="amount",
            type="float",
            default=1.0,
            min=0.0, max=1.0,
            desc="Blend of the result with the original: 1 = full effect, 0 = unchanged."
        ),
    ],
    examples=[
        "ctx.run_command('wavescale_hdr', {'n_scales': 5, 'compression_factor': 1.5, 'mask_gamma': 5.0})",
        "ctx.run_command('wavescale_hdr', {'n_scales': 4, 'compression_factor': 2.2, 'amount': 0.6})",
    ],
    supports_mono=True,
    supports_rgb=True,
    supports_linear=True,
    supports_nonlinear=True,
))

register(CommandSpec(
    id="wavescale_dark_enhance",
    name="WaveScale Dark Enhance",
    group="Contrast",
    import_path="setiastro.saspro.wavescalede_preset",
    callable_name="run_wavescalede_via_preset",
    ui_method="_open_wavescale_dark_enhance",  # adjust if your main window uses a different name
    summary=(
        "Wavelet-based enhancement of dark / low-contrast structures. "
        "Builds a luminance mask, boosts dark-scale content, and optionally iterates."
    ),
    presets=[
        PresetSpec(
            key="n_scales",
            type="int",
            default=6,
            min=2, max=10,
            desc="Number of wavelet scales. Typical 5–7."
        ),
        PresetSpec(
            key="boost_factor",
            type="float",
            default=5.0,
            min=0.1, max=10.0,   # ✅ match preset dialog
            desc="Boost factor for dark structures."
        ),
        PresetSpec(
            key="mask_gamma",
            type="float",
            default=1.0,
            min=0.1, max=10.0,
            desc="Gamma shaping for the protection mask."
        ),
        PresetSpec(
            key="iterations",
            type="int",
            default=2,
            min=1, max=10,
            desc="Extra enhancement passes."
        ),
        PresetSpec(
            key="amount",
            type="float",
            default=1.0,
            min=0.0, max=1.0,
            desc="Blend of the result with the original: 1 = full effect, 0 = unchanged."
        ),
    ],
    examples=[
        "ctx.run_command('wavescale_dark_enhance', {'n_scales': 6, 'boost_factor': 5.0, 'amount': 0.7})",
        "ctx.run_command('wavescale_dark_enhance', {'n_scales': 7, 'boost_factor': 6.5, 'mask_gamma': 1.3, 'iterations': 3})",
    ],
    supports_mono=True,
    supports_rgb=True,
    supports_linear=True,
    supports_nonlinear=True,
))


# ---------------- Geometry (headless) ----------------

register(CommandSpec(
    id="geom_invert",
    title="Invert",
    group="Geometry",
    headless_method="_apply_geom_invert_to_doc",
))

register(CommandSpec(
    id="geom_flip_horizontal",
    title="Flip Horizontal",
    group="Geometry",
    headless_method="_apply_geom_flip_h_to_doc",
))

register(CommandSpec(
    id="geom_flip_vertical",
    title="Flip Vertical",
    group="Geometry",
    headless_method="_apply_geom_flip_v_to_doc",
))

register(CommandSpec(
    id="geom_rotate_clockwise",
    title="Rotate 90° CW",
    group="Geometry",
    headless_method="_apply_geom_rot_cw_to_doc",
))

register(CommandSpec(
    id="geom_rotate_counterclockwise",
    title="Rotate 90° CCW",
    group="Geometry",
    headless_method="_apply_geom_rot_ccw_to_doc",
))

register(CommandSpec(
    id="geom_rotate_180",
    title="Rotate 180°",
    group="Geometry",
    headless_method="_apply_geom_rot_180_to_doc",
))

register(CommandSpec(
    id="geom_rescale",
    title="Rescale",
    group="Geometry",
    headless_method="_apply_geom_rescale_preset_to_doc",
    presets=[
        PresetSpec("factor", "float", default=1.0, min=0.05, max=20.0,
                   desc="Scale multiplier."),
    ],
))

register(CommandSpec(
    id="aberration_ai",
    title="Aberration AI",
    group="Optics",
    import_path="setiastro.saspro.aberration_ai_preset",
    callable_name="run_aberration_ai_via_preset",
    # ui_method="open_aberration_ai_dialog",   # if you have one; otherwise omit
    presets=[
        PresetSpec(
            "model", "path", default="",
            desc="Path to .onnx model. If empty, uses QSettings('AberrationAI/model_path')."
        ),
        PresetSpec(
            "patch", "int", default=512, min=128, max=2048,
            desc="Patch size for tiled inference. CoreML is clamped to 128."
        ),
        PresetSpec(
            "overlap", "int", default=64, min=16, max=512,
            desc="Overlap between patches."
        ),
        PresetSpec(
            "border_px", "int", default=10, min=0, max=64,
            desc="Border in pixels to preserve from the original."
        ),
        PresetSpec(
            "auto_gpu", "bool", default=True,
            desc="Auto-pick best GPU provider if available (forced off on Apple Silicon)."
        ),
        PresetSpec(
            "provider", "enum", default="CPUExecutionProvider",
            enum=[
                "CPUExecutionProvider",
                "DmlExecutionProvider",
                "CUDAExecutionProvider",
                "CoreMLExecutionProvider",
            ],
            desc="Explicit provider when auto_gpu=False."
        ),
    ],
    supports_mono=True,
    supports_rgb=True,
))

register(CommandSpec(
    id="convo",
    title="Convolution / Deconvolution",
    group="Blur & Sharpen",
    import_path="setiastro.saspro.convo_preset",
    callable_name="run_convo_via_preset",
    aliases=[
        "convolution",
        "deconvolution",
        "convo_deconvo",   # keep backward compat
    ],
    presets=[
        PresetSpec("op", "enum", default="convolution",
                   # "denoise" is what the Classical Denoise tab saves ("tv" = its old name);
                   # it was missing here, so the command runner refused those presets.
                   enum=["convolution", "deconvolution", "denoise", "tv"],
                   desc="Operation type."),

        # shared strength (used by all ops)
        PresetSpec("strength", "float", default=1.0, min=0.0, max=1.0,
                   desc="Blend strength."),

        # --- convolution ---
        PresetSpec("radius", "float", default=5.0, min=0.1, max=200.0,
                   desc="Convolution PSF radius (px)."),
        PresetSpec("kurtosis", "float", default=2.0, min=0.1, max=10.0,
                   desc="Convolution PSF kurtosis (σ)."),
        PresetSpec("aspect", "float", default=1.0, min=0.1, max=10.0,
                   desc="Convolution PSF aspect ratio."),
        PresetSpec("rotation", "float", default=0.0, min=0.0, max=360.0,
                   desc="Convolution PSF rotation (deg)."),

        # --- convolution with a custom kernel (SASPRO_CUSTOM_KERNEL_V1) ---
        # No defaults here on purpose: a "kernel" in the preset is what selects
        # the custom grid, so these keys must not be filled in for other presets.
        PresetSpec("kernel", "list",
                   desc="Custom kernel: rows of weights, square, 3×3 / 5×5 / 7×7 / 9×9, e.g. "
                        "[[0,-1,0],[-1,5,-1],[0,-1,0]]. When present it replaces the PSF "
                        "(radius, kurtosis, aspect, rotation). The grid is laid over the pixels "
                        "as written (correlation)."),
        PresetSpec("kernel_divisor", "float",
                   desc="Custom kernel: the weighted sum is divided by this. 0 or absent = "
                        "automatic (the sum of the weights, or 1 when they sum to 0)."),
        PresetSpec("kernel_offset", "float", min=-1.0, max=1.0,
                   desc="Custom kernel: added to the result (default 0)."),
        PresetSpec("kernel_abs", "bool",
                   desc="Custom kernel: take the absolute value of the result (default False)."),
        PresetSpec("kernel_passes", "int", min=1, max=50,
                   desc="Custom kernel: how many times the kernel is applied (default 1)."),

        # --- deconvolution general ---
        PresetSpec("algo", "enum", default="Richardson-Lucy",
                   enum=["Richardson-Lucy", "Wiener", "Larson-Sekanina", "Van Cittert"],
                   desc="Deconvolution algorithm."),

        # RL/Wiener PSF
        PresetSpec("psf_radius", "float", default=3.0, min=0.1, max=100.0,
                   desc="Deconvolution PSF radius (px)."),
        PresetSpec("psf_kurtosis", "float", default=2.0, min=0.1, max=10.0,
                   desc="Deconvolution PSF kurtosis (σ)."),
        PresetSpec("psf_aspect", "float", default=1.0, min=0.1, max=10.0,
                   desc="Deconvolution PSF aspect ratio."),
        PresetSpec("psf_rotation", "float", default=0.0, min=0.0, max=360.0,
                   desc="Deconvolution PSF rotation (deg)."),

        # RL options
        PresetSpec("rl_iter", "int", default=30, min=1, max=200,
                   desc="Richardson–Lucy iterations."),
        PresetSpec("rl_reg", "enum", default="None (Plain R–L)",
                   enum=["None (Plain R–L)", "Tikhonov (L2)", "Total Variation (TV)"],
                   desc="RL regularization."),
        PresetSpec("rl_dering", "bool", default=True,
                   desc="RL de-ring bilateral pass."),
        PresetSpec("luminance_only", "bool", default=True,
                   desc="Run RL/Wiener on L* only."),

        # Wiener options
        PresetSpec("wiener_nsr", "float", default=0.01, min=0.0, max=1.0,
                   desc="Wiener NSR."),
        PresetSpec("wiener_reg", "enum", default="None (Classical Wiener)",
                   enum=["None (Classical Wiener)", "Tikhonov (L2)"],
                   desc="Wiener regularization."),
        PresetSpec("wiener_dering", "bool", default=True,
                   desc="Wiener de-ring pass."),

        # Larson–Sekanina
        PresetSpec("ls_rstep", "float", default=0.0, min=0.0, max=50.0,
                   desc="LS radial step (px)."),
        PresetSpec("ls_astep", "float", default=1.0, min=0.1, max=360.0,
                   desc="LS angular step (deg)."),
        PresetSpec("ls_operator", "enum", default="Divide",
                   enum=["Divide", "Subtract"],
                   desc="LS operator."),
        PresetSpec("ls_blend", "enum", default="SoftLight",
                   enum=["SoftLight", "Screen"],
                   desc="LS blend mode."),

        # Van Cittert
        PresetSpec("vc_iter", "int", default=10, min=1, max=1000,
                   desc="Van Cittert iterations."),
        PresetSpec("vc_relax", "float", default=0.2, min=0.0, max=1.0,
                   desc="Van Cittert relaxation."),

        # --- TV ---
        PresetSpec("tv_weight", "float", default=0.10, min=0.0, max=1.0,
                   desc="TV denoise weight."),
        PresetSpec("tv_iter", "int", default=10, min=1, max=100,
                   desc="TV iterations."),
        PresetSpec("tv_multichannel", "bool", default=True,
                   desc="TV multi-channel."),
    ],
    supports_mono=True,
    supports_rgb=True,
))

register(CommandSpec(
    id="syqon_prism",
    title="SyQon Prism",
    group="AI",
    import_path="setiastro.saspro.syqon_tools",
    callable_name="run_syqon_prism_via_preset",
    summary=(
        "SyQon Prism denoise. Uses the installed Prism model and the same "
        "headless path as the SyQon Tools panel. Supports optional temporary "
        "MTF stretch, AMP, tiling, overlap, reflect edge padding, and strength."
    ),
    presets=[
        PresetSpec(
            "model_kind", "enum", default="prism_mini",
            enum=["prism_mini", "prism_deep"],
            desc="Which installed Prism model to use."
        ),
        PresetSpec(
            "tile_size", "int", default=512, min=128, max=2048,
            desc="Tile size for Prism inference."
        ),
        PresetSpec(
            "overlap", "int", default=64, min=0, max=1024,
            desc="Tile overlap in pixels."
        ),
        PresetSpec(
            "pad", "int", default=96, min=0, max=2048,
            desc="Whole-image reflect padding in pixels before inference."
        ),
        PresetSpec(
            "strength", "float", default=0.85, min=0.0, max=1.0,
            desc="Blend amount between original and denoised result."
        ),
        PresetSpec(
            "use_mtf", "bool", default=False,
            desc="Apply temporary MTF stretch before Prism."
        ),
        PresetSpec(
            "mtf_target_median", "float", default=0.10, min=0.01, max=0.50,
            desc="Temporary MTF stretch target median."
        ),
        PresetSpec(
            "use_amp", "bool", default=False,
            desc="Use mixed precision when supported."
        ),
    ],
    examples=[
        "ctx.run_command('syqon_prism', {'model_kind': 'prism_mini'})",
        "ctx.run_command('syqon_prism', {'model_kind': 'prism_deep', 'tile_size': 768, 'overlap': 96, 'strength': 0.9})",
        "ctx.run_command('prism', {'use_mtf': True, 'mtf_target_median': 0.10, 'use_amp': True})",
    ],
    supports_mono=True,
    supports_rgb=True,
    supports_linear=True,
    supports_nonlinear=True,
))

register(CommandSpec(
    id="syqon_starless",
    title="SyQon Starless",
    group="Star Tools",
    import_path="setiastro.saspro.syqon_tools",
    callable_name="run_syqon_starless_via_preset",
    summary=(
        "SyQon starless / Axiom-style star removal through the SyQon Tools "
        "headless path. Internally routes to the SyQon starless engine via the "
        "remove-stars preset pipeline."
    ),
    presets=[
        PresetSpec(
            "starless_model_kind", "enum", default="nadir",
            enum=["nadir"],
            desc="SyQon starless model variant. Current default is nadir."
        ),
        PresetSpec(
            "starless_tile_size", "int", default=512, min=128, max=2048,
            desc="Tile size for starless inference."
        ),
        PresetSpec(
            "starless_overlap", "int", default=64, min=0, max=1024,
            desc="Tile overlap in pixels."
        ),
        PresetSpec(
            "starless_make_stars", "bool", default=True,
            desc="Also create a stars-only companion result if supported."
        ),
        PresetSpec(
            "starless_pad_edges", "bool", default=True,
            desc="Reflect-pad edges before inference."
        ),
        PresetSpec(
            "starless_pad_pixels", "int", default=128, min=0, max=2048,
            desc="Edge padding size in pixels."
        ),
        PresetSpec(
            "starless_stars_extract", "enum", default="subtract",
            enum=["subtract", "unscreen", "additive"],
            desc="Stars-only extraction/blend mode."
        ),
    ],
    examples=[
        "ctx.run_command('syqon_starless', {})",
        "ctx.run_command('axiom', {'starless_tile_size': 768, 'starless_overlap': 96})",
        "ctx.run_command('syqon_starless', {'starless_make_stars': True, 'starless_pad_edges': True, 'starless_pad_pixels': 128, 'starless_stars_extract': 'subtract'})",
    ],
    supports_mono=True,
    supports_rgb=True,
    supports_linear=True,
    supports_nonlinear=True,
))

register(CommandSpec(
    id="cosmic_clarity",
    title="Cosmic Clarity",
    group="AI",
    import_path="setiastro.saspro.cosmicclarity_preset",
    callable_name="run_cosmicclarity_via_preset",
    presets=[
        PresetSpec("mode", "enum", default="sharpen",
                   enum=["sharpen", "denoise", "both", "superres", "dust", "planetary"],
                   desc="Which CC pipeline to run. dust is the Dust and Donut Remover and planetary "
                        "is Planetary Sharpening (both Cosmic Clarity 5 only)."),
        PresetSpec("ai_version", "enum", default="AI4", enum=["AI4", "AI5"],
                   desc="Cosmic Clarity generation for sharpen / denoise / both / superres: AI4, or AI5 "
                        "(Cosmic Clarity 5; needs its licence and models on this computer)."),

        PresetSpec("gpu", "bool", default=True,
                   desc="Use GPU acceleration when available."),

        PresetSpec("create_new_view", "bool", default=False,
                   desc="Create new view instead of overwriting active."),

        # --- Sharpen presets ---
        PresetSpec("sharpening_mode", "enum", default="Both",
                   enum=["Both", "Stellar Only", "Non-Stellar Only"],
                   desc="Sharpening mode."),
        PresetSpec("auto_psf", "bool", default=True,
                   desc="Auto-detect PSF for non-stellar sharpening."),
        PresetSpec("nonstellar_psf", "float", default=3.0, min=1.0, max=8.0,
                   desc="Non-stellar PSF strength (1–8)."),
        PresetSpec("stellar_amount", "float", default=0.50, min=0.0, max=1.0,
                   desc="Stellar sharpening amount."),
        PresetSpec("nonstellar_amount", "float", default=0.50, min=0.0, max=1.0,
                   desc="Non-stellar sharpening amount."),
        PresetSpec("sharpen_channels_separately", "bool", default=False,
                   desc="Sharpen R/G/B separately (RGB only)."),

        # --- Denoise presets ---
        PresetSpec("denoise_luma", "float", default=0.50, min=0.0, max=1.0,
                   desc="Luminance denoise strength."),
        PresetSpec("denoise_color", "float", default=0.50, min=0.0, max=1.0,
                   desc="Color denoise strength."),
        PresetSpec("denoise_mode", "enum", default="full",
                   enum=["full", "luminance"],
                   desc="Denoise mode."),
        PresetSpec("separate_channels", "bool", default=False,
                   desc="Denoise RGB channels separately."),

        # --- SuperRes presets ---
        PresetSpec("scale", "int", default=2, min=2, max=4,
                   desc="Super-resolution scale factor."),

        # --- Cosmic Clarity 5 (AI5) presets; the defaults are the dialog's ---
        PresetSpec("ai5_spike_rule", "bool", default=True,
                   desc="AI5 sharpen: keep the faint far ends of diffraction spikes as they are."),
        PresetSpec("ai5_correct_lite", "bool", default=False,
                   desc="AI5 sharpen: the Lite correct model (smaller and faster, for slower computers; it "
                        "corrects less). Where it is not installed, the standard model runs."),
        PresetSpec("ai5_sharpen_lite", "bool", default=False,
                   desc="AI5 sharpen: the Lite sharpen model (smaller and faster, for slower computers). "
                        "Where it is not installed, the standard model runs."),
        PresetSpec("ai5_denoise_mode", "enum", default="normal",
                   enum=["normal", "lumcolor", "banding", "freq", "walking"],
                   desc="AI5 denoise option: normal noise (one amount: give denoise_luma and denoise_color the "
                        "same value), lumcolor (the same with the two amounts apart), whole-row / whole-column "
                        "banding, fine / coarse by separate amounts, or walking noise."),
        PresetSpec("ai5_denoise_lite", "bool", default=False,
                   desc="AI5 denoise: the Lite model (smaller and faster, for slower computers). "
                        "It has the normal and lumcolor options only."),
        PresetSpec("ai5_dn_fine_luma", "float", default=1.0, min=0.0, max=1.0,
                   desc="AI5 denoise, freq option: share of fine luminance noise removed."),
        PresetSpec("ai5_dn_coarse_luma", "float", default=1.0, min=0.0, max=1.0,
                   desc="AI5 denoise, freq option: share of coarse luminance noise removed."),
        PresetSpec("ai5_dn_fine_color", "float", default=1.0, min=0.0, max=1.0,
                   desc="AI5 denoise, freq option: share of fine color noise removed."),
        PresetSpec("ai5_dn_coarse_color", "float", default=1.0, min=0.0, max=1.0,
                   desc="AI5 denoise, freq option: share of coarse color noise removed."),
        PresetSpec("ai5_dn_scale", "float", default=6.0, min=1.5, max=32.0,
                   desc="AI5 denoise, freq option: detail size (px) where fine ends and coarse begins."),
        PresetSpec("ai5_dn_snr", "float", default=3.0, min=0.0, max=50.0,
                   desc="AI5 denoise, freq option: coarse noise is removed only below this SNR (0 = everywhere)."),
        PresetSpec("dust_strength", "float", default=1.0, min=0.0, max=2.0,
                   desc="Dust and Donut Remover: how much of the dust found is corrected."),
        PresetSpec("dust_correction", "enum", default="divide", enum=["divide", "subtract"],
                   desc="Dust and Donut Remover: divide by a dust flat, or add the missing light back."),
        PresetSpec("dust_map", "bool", default=True,
                   desc="Dust and Donut Remover: also open the dust map as a new image."),
        PresetSpec("ai5_pl_blur", "str", default="auto",
                   desc="Planetary Sharpening: the blur to take out, auto (measured from the image) "
                        "or its width in px (FWHM)."),
        PresetSpec("ai5_pl_amount", "float", default=1.0, min=0.0, max=1.0,
                   desc="Planetary Sharpening: how strongly to sharpen (1 = take out all of the blur)."),
        PresetSpec("ai5_sr_grain", "float", default=0.0, min=0.0, max=1.0,
                   desc="AI5 super resolution: new fine grain added to the enlarged image "
                        "(0 = none, 1 = as much as an image taken at this scale would have)."),
    ],
    supports_mono=True,
    supports_rgb=True,
))

register(CommandSpec(
    id="debayer",
    title="Debayer",
    group="Color / CFA",
    import_path="setiastro.saspro.debayer",
    callable_name="run_debayer_via_preset",
    presets=[
        PresetSpec(
            "pattern", "enum", default="auto",
            enum=["auto", "RGGB", "BGGR", "GRBG", "GBRG"],
            desc="Bayer pattern to use. 'auto' tries header then scoring."
        ),
        PresetSpec(
            "method", "enum", default="auto",
            enum=["auto", "edge", "bilinear", "AHD", "DHT"],
            desc="Debayer method. Edge/Bilinear for Bayer; AHD/DHT for X-Trans."
        ),
    ],
    supports_mono=True,   # mosaic is mono input
    supports_rgb=False,   # reject RGB in apply_debayer_preset_to_doc
))

register(CommandSpec(
    id="linear_fit",
    title="Linear Fit",
    group="Calibration",
    import_path="setiastro.saspro.linear_fit",
    callable_name="run_linear_fit_via_preset",
    presets=[
        PresetSpec(
            "rgb_mode_idx", "int", default=0, min=0, max=4,
            desc="RGB target strategy: 0 highest median, 1 lowest, 2 R, 3 G, 4 B."
        ),
        PresetSpec(
            "rescale_mode_idx", "int", default=1, min=0, max=2,
            desc="Out-of-range handling: 0 clip, 1 normalize if needed, 2 leave as-is."
        ),
    ],
    supports_mono=True,
    supports_rgb=True,
    replay_apply_name="apply_linear_fit_to_doc",  # if your CommandSpec supports this hook
))

register(CommandSpec(
    id="morphology",
    title="Morphology",
    group="Masks & Morphology",
    import_path="setiastro.saspro.morphology",
    callable_name="apply_morphology_to_doc",
    presets=[
        PresetSpec(
            "operation", "enum",
            default="erosion",
            enum=["erosion", "dilation", "opening", "closing"],
            desc="Morphological operation."
        ),
        PresetSpec(
            "kernel", "int",
            default=3, min=1, max=31,
            desc="Kernel diameter (odd)."
        ),
        PresetSpec(
            "iterations", "int",
            default=1, min=1, max=10,
            desc="Number of iterations."
        ),
    ],
    supports_mono=True,
    supports_rgb=True,
    replay_apply_name="apply_morphology_to_doc",  # if your CommandSpec supports it
))

register(CommandSpec(
    id="remove_stars",
    title="Remove Stars",
    group="Star Tools",
    import_path="setiastro.saspro.remove_stars_preset",
    callable_name="run_remove_stars_via_preset",
    replay_apply_name="apply_remove_stars_to_doc",
    presets=[
        PresetSpec("tool", "enum", default="starnet",
                   enum=["starnet", "darkstar"],
                   desc="Which star removal engine to use."),

        # StarNet
        PresetSpec("linear", "bool", default=True,
                   desc="Temporary stretch before StarNet then unstretch."),
        PresetSpec("starnet_exe", "path", default="",
                   desc="Optional StarNet exe override; else uses QSettings."),

        # DarkStar
        PresetSpec("disable_gpu", "bool", default=False,
                   desc="Disable GPU for DarkStar."),
        PresetSpec("mode", "enum", default="unscreen",
                   enum=["unscreen", "additive"],
                   desc="DarkStar blending mode."),
        PresetSpec("show_extracted_stars", "bool", default=True,
                   desc="If DarkStar produced stars-only, open it as a new view."),
        PresetSpec("stride", "int", default=512, min=64, max=1024,
                   desc="Chunk/stride size for DarkStar."),
        PresetSpec("darkstar_exe", "path", default="",
                   desc="Optional DarkStar exe override; else uses CosmicClarity root."),
        PresetSpec("ai5", "bool", default=False,
                   desc="DarkStar with the Cosmic Clarity 5 models (needs the AI5 licence and "
                        "models on this computer). Stride is then not used."),
        PresetSpec("protect_galaxies", "bool", default=True,
                   desc="DarkStar: keep the galaxies HyperLEDA lists out of star removal. The image "
                        "must be plate-solved; the galaxy list (7 MB) is downloaded once if missing."),
    ],
    supports_mono=True,
    supports_rgb=True,
))



register(CommandSpec(
    id="nbextract",
    name="Narrowband Channel Extractor (NBExtract)",
    group="Narrowband",
    import_path="setiastro.saspro.nbextract",
    callable_name="run_nbextract_via_preset",
    # ui_method intentionally omitted: the interactive dialog is opened via
    # nbextract.open_nbextract(doc_manager, sasp_data_path, parent). Point this
    # at a main-window opener if you want palette drops to launch the UI.
    notes=(
        "Empirically-calibrated dual-band narrowband channel extraction "
        "(headless). Runs the full pipeline on the ACTIVE RGB document: fetch "
        "stars (image must be plate-solved), fit the per-channel mixing matrix "
        "from Gaia XP spectra integrated over each filter window, then solve "
        "per-pixel via NNLS and emit two new mono documents (line1, line2). "
        "Requires a valid WCS and a local Gaia XP spectral library "
        "(Ultra-Bright/Bright group or better). Q values are auto-derived from "
        "the matrix condition number unless you override q1/q2. By default the "
        "run raises instead of falling back; pass allow_fallback=True to permit "
        "the stellar-flux color-mixing fallback when the XP fit can't be made. "
        "Returns the two created documents."
    ),
    presets=[
        PresetSpec("preset", "enum", default="Ha / OIII",
                   enum=["Ha / OIII", "SII / OIII", "SII / Hβ", "Custom"],
                   desc="Dual-band filter preset. 'Custom' uses the line "
                        "name/center/bandwidth keys below."),
        PresetSpec("line1_name", "str", default="Line1",
                   desc="Custom only: label for the red-side line."),
        PresetSpec("line2_name", "str", default="Line2",
                   desc="Custom only: label for the blue-side line."),
        PresetSpec("center1_nm", "float", min=350.0, max=1000.0,
                   desc="Line-1 filter center wavelength (nm). Omit for the line's "
                        "own; needed with 'Custom'."),
        PresetSpec("center2_nm", "float", min=350.0, max=1000.0,
                   desc="Line-2 filter center wavelength (nm). Omit for the line's "
                        "own; needed with 'Custom'."),
        PresetSpec("bw1_nm", "float", min=0.1, max=60.0,
                   desc="Line-1 filter bandwidth FWHM (nm), for any filter preset. "
                        "Omit for the preset's (Ha 7, SII 7); needed with 'Custom'."),
        PresetSpec("bw2_nm", "float", min=0.1, max=60.0,
                   desc="Line-2 filter bandwidth FWHM (nm), for any filter preset. "
                        "Omit for the preset's (OIII 6.5, Hβ 6.5); needed with 'Custom'."),
        PresetSpec("max_cal_stars", "int", default=300, min=6, max=2000,
                   desc="Cap on Gaia XP calibration stars (brightest first)."),
        PresetSpec("sep_sigma", "float", default=5.0, min=0.5, max=50.0,
                   desc="SEP detection threshold (sigma) for re-detecting stars."),
        PresetSpec("stretch", "bool", default=True,
                   desc="Match each output channel's median to its source channel."),
        PresetSpec("q1", "float", min=0.0, max=1.0,
                   desc="Override line-1 NNLS/raw blend (0=raw, 1=full NNLS). "
                        "Omit to use the auto value."),
        PresetSpec("q2", "float", min=0.0, max=1.0,
                   desc="Override line-2 NNLS/raw blend. Omit for auto."),
        PresetSpec("allow_fallback", "bool", default=False,
                   desc="Permit the stellar-flux WB fallback when the XP mixing "
                        "matrix cannot be fitted."),
    ],
    aliases=[
        "nb_extract", "narrowband_extract",
        "narrowband_channel_extractor", "extract_narrowband", "nbx",
    ],
    examples=[
        "ctx.run_command('nbextract', {'preset': 'Ha / OIII'})",
        "ctx.run_command('nbextract', {'preset': 'SII / OIII', 'max_cal_stars': 500, 'sep_sigma': 4.0})",
        "ctx.run_command('nbextract', {'preset': 'Custom', 'line1_name': 'Ha', 'line2_name': 'OIII', 'center1_nm': 656.28, 'bw1_nm': 3.0, 'center2_nm': 500.7, 'bw2_nm': 3.0})",
        "ctx.run_command('nbextract', {'preset': 'Ha / OIII', 'q1': 0.7, 'q2': 0.6})",
        "ctx.run_command('nbextract', {'preset': 'Ha / OIII', 'allow_fallback': True})",
    ],
    supports_mono=False,
    supports_rgb=True,
    supports_linear=True,
    supports_nonlinear=True,
))


# SPCC and SSSC share one preset shape (spectral_calibration_preset). No
# defaults on purpose: a key left out takes the value saved by the window, so
# an empty preset calibrates with the user's current settings.
def _spectral_calibration_presets(sssc: bool) -> list:
    specs = [
        PresetSpec("white_reference", "str",
                   desc="SED key of the star that should come out white: 'G2V' "
                        "(the Sun, usual), 'A0V' (Vega) or another Pickles type."),
        PresetSpec("osc_camera", "str",
                   desc="One-shot colour camera, DSLR or smart telescope, as in the window's "
                        "OSC camera list (e.g. 'ZWO ASI533MC Pro'): its own colour curves are "
                        "used for R, G and B" + ("" if sssc else ", and no sensor curve") +
                        ". '' for a mono camera + filters."),
    ]
    if not sssc:
        specs.append(PresetSpec("sensor", "str",
                                desc="Sensor QE curve name, as in the Curve Manager."))
    specs += [
        PresetSpec("r_filter", "str",
                   desc="R filter curve name, or '(None)'. A narrowband filter can be named by "
                        "line and width: 'NB_SII_7NM' (lines HA, HB, OIII, SII, NII, or a "
                        "wavelength in nm such as 'NB_589.0_10NM')."),
        PresetSpec("g_filter", "str", desc="G filter curve name, or '(None)' (e.g. 'NB_HA_7NM')."),
        PresetSpec("b_filter", "str", desc="B filter curve name, or '(None)' (e.g. 'NB_OIII_7NM')."),
        PresetSpec("lp_filter", "str",
                   desc="First LP / UV-IR cut filter curve, or '(None)'. A dual-, tri- or quad-band "
                        "filter by its lines and widths: 'NB_OIII_7NM+HA_7NM'."),
        PresetSpec("lp_filter2", "str", desc="Second LP / cut filter curve, or '(None)'."),
        PresetSpec("nb_balance", "enum", enum=["white", "line"],
                   desc="With one narrowband filter per channel on a mono camera: 'white' (the "
                        "white reference star comes out white) or 'line' (equal emission-line "
                        "energy in each filter's line comes out equal)."),
        PresetSpec("neutralize", "bool",
                   desc="Remove each channel's pedestal and neutralise the sky "
                        "background before calibrating (on when left out)."),
        PresetSpec("auto_sigma", "bool",
                   desc="Pick the star detection σ automatically."),
        PresetSpec("sep_sigma", "int", min=2, max=100,
                   desc="Star detection σ when auto_sigma is off."),
    ]
    if sssc:
        specs += [
            PresetSpec("camera_label", "str",
                       desc="Camera / rig name: with the filters it names the "
                            "session history the run is saved under."),
            PresetSpec("n_ctrl", "int", min=4, max=24,
                       desc="Control points per channel for the Stage 3 R(λ) solve."),
            PresetSpec("max_stars", "int", min=100, max=2000,
                       desc="Most calibrator stars measured (brightest first)."),
        ]
    return specs


register(CommandSpec(
    id="sfcc",
    name="Spectrophotometric Flux Color Calibration (SPCC)",
    group="Color",
    import_path="setiastro.saspro.spectral_calibration_preset",
    callable_name="run_sfcc_via_preset",
    notes=(
        "Colour calibration from the spectra of the stars in the image (Gaia XP, "
        "Pickles templates) through the filter and sensor curves, with no window. "
        "Plate-solves the image first if it has no WCS. Every key is optional: a "
        "key left out takes the SPCC window's saved setting, so {} calibrates "
        "with the current SPCC settings. Applied as one undoable step."
    ),
    presets=_spectral_calibration_presets(sssc=False),
    aliases=["spcc"],
    examples=[
        "ctx.run_command('sfcc', {})",
        "ctx.run_command('sfcc', {'white_reference': 'G2V', 'neutralize': True})",
    ],
    supports_mono=False,
    supports_rgb=True,
    supports_linear=True,
    supports_nonlinear=True,
))


register(CommandSpec(
    id="sssc",
    name="Spectrophotometric Standard Star Calibration (SSSC)",
    group="Color",
    import_path="setiastro.saspro.spectral_calibration_preset",
    callable_name="run_sssc_via_preset",
    notes=(
        "Colour calibration that solves the camera's response from Gaia XP star "
        "spectra through the filter curves (no sensor curve), with no window. "
        "Plate-solves the image first if it has no WCS. Each run is saved to the "
        "session history of its filters and camera name, as in the window. Every "
        "key is optional: a key left out takes the SSSC window's saved setting, so "
        "{} calibrates with the current SSSC settings. Applied as one undoable step."
    ),
    presets=_spectral_calibration_presets(sssc=True),
    examples=[
        "ctx.run_command('sssc', {})",
        "ctx.run_command('sssc', {'camera_label': 'IMX492 EdgeHD', 'neutralize': True})",
    ],
    supports_mono=False,
    supports_rgb=True,
    supports_linear=True,
    supports_nonlinear=True,
))


# ---------------- Repair ----------------

register(CommandSpec(
    id="banding_blaster",
    name="Banding Blaster",
    group="Repair",
    import_path="setiastro.saspro.banding_blaster",
    callable_name="apply_banding_blaster_preset_to_doc",
    ui_method="_open_banding_blaster",
    summary=(
        "Reduces row (horizontal) or column (vertical) banding across the whole "
        "image: each row is shifted so its median sits at the channel's global "
        "median. Port of CanonBandingReduction by Georg Viehoever. Blends with "
        "the active destination mask."
    ),
    presets=[
        PresetSpec(
            key="direction", type="enum", default="horizontal",
            enum=["horizontal", "vertical"],
            desc="horizontal = row banding (Canon DSLRs), vertical = column banding.",
        ),
        PresetSpec(
            key="amount", type="float", default=1.0, min=0.0, max=4.0,
            desc="Strength. 1.0 brings each row's median to the global median.",
        ),
        PresetSpec(
            key="protect_highlights", type="bool", default=True,
            desc="Leave bright pixels (stars, cores) out of the row medians.",
        ),
        PresetSpec(
            key="sigma", type="float", default=1.0, min=0.01, max=5.0,
            desc="With protect_highlights: pixels above median + sigma x robust "
                 "sigma are left out. Lower = more rejected.",
        ),
    ],
    aliases=["banding", "banding_reduction"],
    examples=[
        "ctx.run_command('banding_blaster', {'direction': 'horizontal'})",
        "ctx.run_command('banding_blaster', {'direction': 'vertical', 'amount': 0.8, 'sigma': 0.5})",
    ],
    supports_mono=True,
    supports_rgb=True,
    supports_linear=True,
    supports_nonlinear=True,
))
