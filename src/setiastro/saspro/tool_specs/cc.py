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

# Present in every preset, even for a sub-command that has no option for them.
_BASE = {"chunk_size": 256, "overlap": 64, "temp_stretch": False, "target_median": 0.25}


def _engine(inp, out, preset, progress_cb=None):
    # Imported here, never at module level: `cc --help` must not load torch.
    from setiastro.saspro.cosmicclarity_headless import run_cosmicclarity_on_file
    return run_cosmicclarity_on_file(inp, out, preset, progress_cb=progress_cb)


_IO = [
    Param("input", "str", None, "Input image path", short="-i", required=True, in_preset=False),
    Param("output", "str", None, "Output image path", short="-o", required=True, in_preset=False),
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
_CORRECT_MODE = Param(
    "stellar_correct_mode", "choice", "sharpen_only",
    "Stellar correction mode: sharpen_only (default), correct_only (aberration correction, no sharpen), "
    "or correct_sharpen (aberration correction then sharpen).",
    choices=["sharpen_only", "correct_only", "correct_sharpen"])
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


def _cmd(command: str, summary: str, params: list[Param], fixed: dict, post=None) -> ToolSpec:
    return register(ToolSpec(
        id=f"cc_{command}", name=f"Cosmic Clarity {command}", summary=summary,
        params=[*_IO, *params], kind="file",
        cli=CliSpec(command=command, preset_base=dict(_BASE), preset_fixed={"mode": command, **fixed},
                    preset_post=post, engine=_engine)))


_STD = [*_CHUNK, *_TEMP_STRETCH]

_sharpen = _cmd("sharpen", "Sharpen only", [*_STD, *_SHARPEN, _CORRECT_MODE], {})
_correct = _cmd("correct", "Aberration correction only (no sharpening)", _STD, {})
_correct.cli.preset_fixed.update({
    "mode": "sharpen", "stellar_correct_mode": "correct_only", "sharpening_mode": "Both",
    "stellar_amount": 0.5, "nonstellar_amount": 0.5, "nonstellar_psf": 3.0,
    "auto_psf": True, "sharpen_channels_separately": False})
_denoise = _cmd("denoise", "Denoise only", [*_STD, *_DENOISE], {})
_both = _cmd("both", "Sharpen then denoise",
             [*_STD, *_SHARPEN,
              replace(_CORRECT_MODE, help="Stellar correction mode for the sharpen pass."),
              *_DENOISE], {})
_superres = _cmd("superres", "Super resolution", [
    *_CHUNK, Param("scale", "int", 2, "Upscale factor.", choices=[2, 3, 4])], {})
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
    Param("darkstar_mode", "choice", "unscreen", "DarkStar extraction mode.",
          choices=["unscreen", "additive"], flag="--star-removal-mode", dest="darkstar_mode"),
    Param("processing_path", "choice", "hybrid_luma_color", "DarkStar processing path.",
          choices=["mono_per_channel", "hybrid_luma_color", "color_only"],
          flag="--processing-path", dest="darkstar_processing_path"),
    Param("show_extracted_stars", "bool", False,
          "Also produce/preserve the extracted-stars result when supported.", negatable=True),
    Param("edge_padding", "int", 64,
          "Reflect-padding applied before DarkStar to reduce edge artifacts."),
    Param("compatibility_mode", "bool", False, "Enable DarkStar GPU compatibility mode.",
          negatable=True),
], {}, post=_stride_follows_chunk)

# `correct` is a sharpen-engine run with a fixed preset, not a mode of its own.
CC_COMMANDS = [_sharpen, _correct, _denoise, _both, _superres, _satellite, _darkstar]
CC_BY_COMMAND = {s.cli.command: s for s in CC_COMMANDS}
