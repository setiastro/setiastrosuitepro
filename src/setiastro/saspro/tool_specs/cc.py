# src/setiastro/saspro/tool_specs/cc.py
"""
Cosmic Clarity, described once. Each sub-command is a ToolSpec of kind "file":
its params give the options (flag, default, choices, help) AND the preset key
each option lands in; `cli` carries the constants the old hand-written
`_run_cc` added per sub-command. `cli.py` derives the parser and the preset
from these, and hands the preset to `cosmicclarity_headless`.
"""
from __future__ import annotations

from dataclasses import replace

from setiastro.saspro.ops.tool_registry import CliSpec, Param, ToolSpec, register
from setiastro.saspro.ops.tool_cli import row_order_param

# Present in every preset, even for a sub-command that has no option for them.
_BASE = {"chunk_size": 256, "overlap": 64, "temp_stretch": False, "target_median": 0.25}


def _engine(inp, out, preset, progress_cb=None, row_order="source"):
    # Imported here, never at module level: `cc --help` must not load torch.
    from setiastro.saspro.cosmicclarity_headless import run_cosmicclarity_on_file
    return run_cosmicclarity_on_file(inp, out, preset, progress_cb=progress_cb, row_order=row_order)


_IO = [
    Param("input", "str", None, "Input image path", short="-i", required=True, in_preset=False),
    Param("output", "str", None, "Output image path", short="-o", required=True, in_preset=False),
    row_order_param(),
    Param("gpu", "bool", True, "Enable GPU if available", negatable=True),
]
_CHUNK = [
    Param("chunk_size", "int", 256,
          "Tile size for processing (e.g. 256, 384, 512). Larger = faster but more VRAM/RAM."),
    Param("overlap", "int", 64,
          "Tile overlap in pixels to reduce seams (typically chunk_size/4)."),
]
_TEMP_STRETCH = [
    Param("temp_stretch", "bool", False,
          "Temporarily stretch linear data before AI processing, then unstretch after.",
          negatable=True),
    Param("target_median", "float", 0.25,
          "Target median used for temporary stretch (default: 0.25)."),
]
_SHARPEN_MODE = Param("sharpening_mode", "choice", "Both",
                      "What to sharpen: the stars, everything but the stars, or both.",
                      choices=["Both", "Stellar Only", "Non-Stellar Only"])
_SHARPEN = [
    _SHARPEN_MODE,
    Param("stellar_amount", "float", 0.5,
          "Stellar sharpening strength, 0 to 1 (0 leaves the stars unchanged)."),
    Param("nonstellar_amount", "float", 0.5, "Non-stellar sharpening strength, 0 to 1."),
    Param("nonstellar_psf", "float", 3.0,
          "Non-stellar PSF radius in pixels, 1.0 to 8.0. Used only with --no-auto-psf."),
    Param("auto_psf", "bool", True,
          "Measure the PSF from the image, tile by tile, instead of using --nonstellar-psf.",
          negatable=True),
    Param("sharpen_channels_separately", "bool", False,
          "Run the mono sharpening model on R, G and B separately instead of the colour path."),
]
# No default here: _ai_defaults fills it in, by generation (AI4 sharpen_only, as before; AI5
# correct_sharpen, the Cosmic Clarity dialog's default).
_CORRECT_MODE = Param(
    "stellar_correct_mode", "choice", None,
    "Stellar correction mode: sharpen_only (the default with AI4), correct_only (aberration correction, "
    "no sharpen), or correct_sharpen (aberration correction then sharpen; the default with AI5).",
    choices=["sharpen_only", "correct_only", "correct_sharpen"])
# Cosmic Clarity 5. The defaults are the Cosmic Clarity dialog's.
_AI = Param("ai_version", "choice", "AI4",
            "Cosmic Clarity generation: AI4, or AI5 (Cosmic Clarity 5; needs its licence and models on "
            "this computer). With AI5 the AI4-only options (PSF, sharpening mode, separate channels, "
            "denoise mode and model, chunk, overlap, temporary stretch) are not used.",
            choices=["AI4", "AI5"])
_AI5_SHARPEN = [
    Param("ai5_spike_rule", "bool", True,
          "AI5: keep the faint far ends of diffraction spikes as they are.", negatable=True),
    Param("ai5_correct_lite", "bool", False,
          "AI5: use the Lite correct model (smaller and faster, for slower computers; it corrects less). "
          "Where it is not installed, the standard model runs."),
    Param("ai5_sharpen_lite", "bool", False,
          "AI5: use the Lite sharpen model (smaller and faster, for slower computers). "
          "Where it is not installed, the standard model runs."),
]
_AI5_DENOISE = [
    Param("ai5_denoise_mode", "choice", "normal",
          "AI5 denoise option, one at a time: normal noise (one amount: give both denoise amounts the same "
          "value), lumcolor (the same run, luminance and colour amounts apart), banding along whole rows / "
          "columns, freq (fine and coarse noise by separate amounts), or walking noise.",
          choices=["normal", "lumcolor", "banding", "freq", "walking"]),
    Param("ai5_denoise_lite", "bool", False,
          "AI5: use the Lite denoise model (smaller and faster, for slower computers). "
          "Normal and lumcolor options only."),
    Param("ai5_dn_fine_luma", "float", 1.0, "AI5 freq option: share of fine luminance noise removed, 0 to 1."),
    Param("ai5_dn_coarse_luma", "float", 1.0, "AI5 freq option: share of coarse luminance noise removed, 0 to 1."),
    Param("ai5_dn_fine_color", "float", 1.0, "AI5 freq option: share of fine colour noise removed, 0 to 1."),
    Param("ai5_dn_coarse_color", "float", 1.0, "AI5 freq option: share of coarse colour noise removed, 0 to 1."),
    Param("ai5_dn_scale", "float", 6.0,
          "AI5 freq option: detail size in pixels where fine noise ends and coarse begins, 1.5 to 32."),
    Param("ai5_dn_snr", "float", 3.0,
          "AI5 freq option: coarse noise is removed only where the signal is below this SNR (0 = everywhere)."),
]


def _ai_defaults(preset: dict) -> None:
    if preset.get("stellar_correct_mode") in (None, "None"):     # (the CLI layer turns a choice into str)
        ai5 = str(preset.get("ai_version", "AI4")).upper() == "AI5"
        preset["stellar_correct_mode"] = "correct_sharpen" if ai5 else "sharpen_only"
_DENOISE = [
    Param("denoise_luma", "float", 0.5, "Luminance denoise strength, 0 to 1."),
    Param("denoise_color", "float", 0.5, "Colour denoise strength, 0 to 1."),
    Param("denoise_mode", "choice", "full",
          "full denoises luminance and colour together; luminance denoises only the "
          "luminance and recombines.", choices=["full", "luminance"]),
    Param("separate_channels", "bool", False,
          "Run the mono denoise model on R, G and B separately. --denoise-color and "
          "--denoise-mode then do nothing."),
    Param("denoise_walking", "bool", False,
          "Use Walking Noise specialist model instead of standard."),
    Param("denoise_lite", "bool", False, "Use Lite (smaller/faster) denoise model."),
]


def _stride_follows_chunk(preset: dict) -> None:
    preset["stride"] = int(preset["chunk_size"])    # legacy compatibility with replay/UI


def _darkstar_post(preset: dict) -> None:
    _stride_follows_chunk(preset)
    # Remove Stars' Dark Star presets say "ai5": True for the Cosmic Clarity 5 models.
    preset["ai5"] = str(preset.get("ai_version", "AI4")).upper() == "AI5"


def _cmd(command: str, summary: str, params: list[Param], fixed: dict, post=None) -> ToolSpec:
    return register(ToolSpec(
        id=f"cc_{command}", name=f"Cosmic Clarity {command}", summary=summary,
        params=[*_IO, *params], kind="file",
        cli=CliSpec(command=command, preset_base=dict(_BASE), preset_fixed={"mode": command, **fixed},
                    preset_post=post, engine=_engine)))


_STD = [*_CHUNK, *_TEMP_STRETCH]

_sharpen = _cmd("sharpen", "Sharpen only", [*_STD, *_SHARPEN, _CORRECT_MODE, _AI, *_AI5_SHARPEN], {},
                post=_ai_defaults)
_correct = _cmd("correct", "Aberration correction only (no sharpening)", [*_STD, _AI], {})
# (The licence command, `cc licence`, is in cli.py: it is not an image command.)
_correct.cli.preset_fixed.update({
    "mode": "sharpen", "stellar_correct_mode": "correct_only", "sharpening_mode": "Both",
    "stellar_amount": 0.5, "nonstellar_amount": 0.5, "nonstellar_psf": 3.0,
    "auto_psf": True, "sharpen_channels_separately": False})
_denoise = _cmd("denoise", "Denoise only", [*_STD, *_DENOISE, _AI, *_AI5_DENOISE], {})
_both = _cmd("both", "Sharpen then denoise",
             [*_STD, *_SHARPEN,
              replace(_CORRECT_MODE, help="Stellar correction mode for the sharpen pass (default: "
                                          "sharpen_only with AI4, correct_sharpen with AI5)."),
              *_DENOISE, _AI, *_AI5_SHARPEN, *_AI5_DENOISE], {}, post=_ai_defaults)
_superres = _cmd("superres", "Super resolution", [
    *_CHUNK, Param("scale", "int", 2, "Upscale factor.", choices=[2, 3, 4]),
    replace(_AI, help="Cosmic Clarity generation: AI4, or AI5 (the Cosmic Clarity 5 Super Resolution model; "
                      "needs the AI5 licence and models on this computer). With AI5, chunk and overlap "
                      "are not used."),
    Param("ai5_sr_grain", "float", 0.0,
          "AI5: new fine grain added to the enlarged image, matched to the image's own noise, 0 to 1 "
          "(0 = none, 1 = as much as an image taken at this scale would have)."),
], {})
_satellite = _cmd("satellite", "Satellite trail removal", [
    *_CHUNK,
    Param("sat_mode", "choice", "full",
          "full finds trails in all three channels; luminance works on the luminance "
          "only, about 3x faster.", choices=["full", "luminance"], flag="--mode", dest="sat_mode"),
    Param("sat_clip_trail", "bool", True,
          "Set trail pixels to 0, which the stacker's rejection treats as no data. "
          "--no-clip-trail fills them in with the AI instead.",
          negatable=True, flag="--clip-trail"),
    Param("sat_sensitivity", "float", 0.10,
          "Detection threshold, 0.01 to 0.50. Lower catches dimmer trails but may "
          "also take bright star edges.", flag="--sensitivity"),
    Param("sat_skip_save", "bool", False,
          "Skip saving output if no satellite trail is detected.", flag="--skip-save"),
], {})
_darkstar = _cmd("darkstar", "DarkStar star removal", [
    Param("chunk_size", "int", 512, "DarkStar chunk size."),
    Param("overlap_frac", "float", 0.125, "DarkStar chunk overlap fraction."),
    Param("darkstar_mode", "choice", "unscreen",
          "How the stars-only image is made (see --show-extracted-stars); the starless image is the "
          "same either way. unscreen: stars = (original - starless) / (1 - starless), to put back with "
          "a screen blend. additive: stars = original - starless, to put back by adding.",
          choices=["unscreen", "additive"], flag="--star-removal-mode", dest="darkstar_mode"),
    Param("processing_path", "choice", "hybrid_luma_color", "DarkStar processing path.",
          choices=["mono_per_channel", "hybrid_luma_color", "color_only"],
          flag="--processing-path", dest="darkstar_processing_path"),
    Param("show_extracted_stars", "bool", False,
          "Also save the stars-only image, beside the output as <output name>_stars (same format).",
          negatable=True),
    Param("edge_padding", "int", 64,
          "Reflect-padding applied before DarkStar to reduce edge artifacts."),
    Param("compatibility_mode", "bool", False, "Enable DarkStar GPU compatibility mode.",
          negatable=True),
    Param("protect_galaxies", "bool", True,
          "Keep small galaxies from being removed as stars: HyperLEDA says which ones are galaxies, so "
          "the file must hold a plate solution; without one Dark Star runs as usual and the log says so. "
          "The galaxy list (7 MB) is downloaded once if it is missing.",
          negatable=True),
    replace(_AI, help="Cosmic Clarity generation: AI4, or AI5 (the Cosmic Clarity 5 Dark Star models; needs "
                      "the AI5 licence and models on this computer). With AI5, chunk, overlap, padding "
                      "and compatibility mode are not used."),
], {}, post=_darkstar_post)
_dust = _cmd("dust", "Dust and donut removal (Cosmic Clarity 5, beta; for linear, calibrated images)", [
    Param("dust_strength", "float", 1.0, "How much of the dust found is corrected, 0 to 2."),
    Param("dust_correction", "choice", "divide",
          "divide: divide by a dust flat made from what was found (as a real flat does); "
          "subtract: add the missing light back.", choices=["divide", "subtract"]),
], {})

_planetary = _cmd("planetary", "Planetary sharpening (Cosmic Clarity 5): stacks of the Sun, the Moon and the "
                  "planets; not stretched", [
    Param("ai5_pl_blur", "str", "auto",
          "The blur to take out: auto (measured from the image) or its width in px (FWHM). A larger "
          "width sharpens more, but never removes more blur than the image has.", flag="--blur", dest="ai5_pl_blur"),
    Param("ai5_pl_amount", "float", 1.0, "How strongly to sharpen, 0 to 1 (1 = take out all of the blur).", flag="--amount",
          dest="ai5_pl_amount"),
], {})

# `correct` is a sharpen-engine run with a fixed preset, not a mode of its own.
CC_COMMANDS = [_sharpen, _correct, _denoise, _both, _superres, _satellite, _darkstar, _dust, _planetary]
CC_BY_COMMAND = {s.cli.command: s for s in CC_COMMANDS}
