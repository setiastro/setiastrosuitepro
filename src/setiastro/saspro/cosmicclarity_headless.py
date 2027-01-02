#saspro/cosmicclarity_headless.py
from __future__ import annotations

import sys
import numpy as np
from typing import Callable, Optional
from pathlib import Path
from setiastro.saspro.legacy.image_manager import (
    load_image, save_image, header_loaded_bottom_up, fits_row_order_for_save)

from setiastro.saspro.cosmicclarity_engines.sharpen_engine import sharpen_rgb01
from setiastro.saspro.cosmicclarity_engines.denoise_engine import denoise_rgb01
from setiastro.saspro.cosmicclarity_engines.superres_engine import superres_rgb01
from setiastro.saspro.cosmicclarity_engines.satellite_engine import (
    get_satellite_models,
    satellite_remove_image,
)

def _get_darkstar():
    import os
    import sys
    # On Linux, when invoked as a subprocess from PixInsight, the inherited
    # LD_LIBRARY_PATH includes PI's Qt6 libs which clash with PyQt6.
    # Stripping PI paths from the environment before importing PyQt6 resolves
    # the undefined symbol crash.
    if sys.platform.startswith("linux"):
        lp = os.environ.get("LD_LIBRARY_PATH", "")
        filtered = ":".join(
            p for p in lp.split(":")
            if "PixInsight" not in p and "pixinsight" not in p
        )
        os.environ["LD_LIBRARY_PATH"] = filtered

    from setiastro.saspro.remove_stars import darkstar_starless_from_array
    return darkstar_starless_from_array

ProgressCB = Optional[Callable[[int, int], bool]]  # (done,total)->continue?


# ---------------------------------------------------------------------------
# Overlap is authored as a PERCENTAGE of the tile/chunk (0-50%).
#
# Capping at 50% guarantees overlap < chunk_size, which permanently rules out
# the pathological "overlap almost equals the tile" case where per-tile work
# (and therefore total runtime) grows hyperbolically and a run looks hung.
# The tiling engines still consume raw pixels, so we convert at the boundary.
# ---------------------------------------------------------------------------
OVERLAP_PCT_CHOICES = [0, 5, 10, 15, 20, 25, 30, 40, 50]
OVERLAP_PCT_MAX = 50.0
DEFAULT_OVERLAP_PCT = 25.0  # 25% of 256 == 64px, the historic default


def clamp_overlap_pct(value) -> float:
    """Coerce a value to a valid overlap percentage in [0, 50]."""
    try:
        pct = float(value)
    except (TypeError, ValueError):
        return DEFAULT_OVERLAP_PCT
    if pct < 0.0:
        return 0.0
    if pct > OVERLAP_PCT_MAX:
        return OVERLAP_PCT_MAX
    return pct


def parse_overlap_pct(text) -> float:
    """Parse combo/spin text like '25%' or '25' into a clamped percentage."""
    s = str(text).strip().rstrip("%").strip()
    return clamp_overlap_pct(s)


def nearest_overlap_pct(value) -> int:
    """Snap a percentage to the nearest UI choice in OVERLAP_PCT_CHOICES."""
    pct = clamp_overlap_pct(value)
    return min(OVERLAP_PCT_CHOICES, key=lambda c: abs(c - pct))


def resolve_overlap_px(preset: dict, chunk_size: Optional[int] = None) -> int:
    """
    Resolve the pixel overlap to hand to the tiling engines from a preset.

    Prefers the new percentage key ``overlap_pct`` (0-50). For backward
    compatibility with presets/settings saved before this change, a raw pixel
    ``overlap`` key is still honored when no percentage is present. In every
    case the result is clamped to [0, chunk_size // 2], so overlap can never
    reach the tile size regardless of what an old preset asked for.
    """
    if chunk_size is None:
        chunk_size = int(preset.get("chunk_size", 256))
    chunk_size = max(64, int(chunk_size))

    if preset.get("overlap_pct") is not None:
        pct = clamp_overlap_pct(preset.get("overlap_pct"))
        px = int(round(chunk_size * pct / 100.0))
    else:
        # Legacy: raw pixel overlap authored before the %-overlap change.
        try:
            px = int(preset.get("overlap", 64))
        except (TypeError, ValueError):
            px = 64

    # Hard guarantee: overlap stays strictly below the tile (<= 50%).
    return max(0, min(px, chunk_size // 2))


def _to_rgb01(img: np.ndarray) -> tuple[np.ndarray, bool]:
    """
    Returns (rgb01_float32, was_mono).
    Assumes img is already float in [0,1] OR some other dtype already normalized by load_image.
    Your load_image already tends to return float01; if not, normalize here if needed.
    """
    arr = np.asarray(img)

    was_mono = False
    if arr.ndim == 2:
        was_mono = True
        arr = np.repeat(arr[..., None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        was_mono = True
        arr = np.repeat(arr, 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] >= 3:
        arr = arr[..., :3]
    else:
        raise ValueError(f"Unsupported image shape: {arr.shape}")

    arr = np.asarray(arr, dtype=np.float32)
    arr = np.clip(arr, 0.0, 1.0)
    return arr, was_mono


def _back_to_mono_if_needed(rgb01: np.ndarray, was_mono: bool) -> np.ndarray:
    if not was_mono:
        return rgb01
    # preserve “mono stays mono”: any channel is fine since they’re identical for true mono workflows
    return np.asarray(rgb01[..., 0], dtype=np.float32)

class _SkipSaveSignal(Exception):
    """Raised internally when sat_skip_save=True and no trail was detected."""
    pass

def run_cosmicclarity_on_array(
    img: np.ndarray,
    preset: dict,
    *,
    progress_cb: ProgressCB = None,
    extras: Optional[dict] = None,
    header=None,
) -> np.ndarray:
    """
    In-process Cosmic Clarity runner using the SAME preset keys your dialog produces.

    Cosmic Clarity 5: "ai_version": "AI5" runs Sharpen / Denoise / Both / Super Resolution with
    the AI5 models (preset keys: see ai5_engine.run_stage); mode "dust" is the Dust and Donut Remover and
    mode "planetary" is Planetary Sharpening (both AI5 only); a Dark Star preset asks for AI5 with "ai5": True, as Remove Stars' presets do.
    These need the Cosmic Clarity 5 licence and models on this computer; without them the
    run raises a RuntimeError that says what is missing.

    Dark Star with "show_extracted_stars": True: pass a dict as `extras` and the stars-only image
    comes back in extras["stars_only"] (mono stays mono), made the way Remove Stars makes it for
    the preset's "darkstar_mode" (unscreen or additive). The return value stays the starless image.

    Dark Star with "protect_galaxies": True keeps the galaxies HyperLEDA lists out of star removal;
    `header` must then hold the image's plate solution (galaxy_protect.Shield).
    """
    mode = str(preset.get("mode", "sharpen")).lower()
    use_gpu = bool(preset.get("gpu", True))
    ai5 = (mode in ("dust", "planetary")
           or str(preset.get("ai_version", "AI4") or "AI4").strip().upper() == "AI5"
           or (mode == "darkstar" and bool(preset.get("ai5", False))))

    chunk_size = int(preset.get("chunk_size", 256))
    if chunk_size < 64:
        chunk_size = 64

    # Overlap is authored as a % of the tile; resolve_overlap_px converts and
    # clamps to <= 50%, so overlap can never approach chunk_size.
    overlap = resolve_overlap_px(preset, chunk_size)

    rgb01, was_mono = _to_rgb01(img)
    out = rgb01

    stages: list[str] = []
    if mode == "sharpen":
        stages.append("sharpen")
    elif mode == "denoise":
        stages.append("denoise")
    elif mode == "both":
        stages.extend(["sharpen", "denoise"])
    elif mode == "superres":
        stages.append("superres")
    elif mode == "satellite":
        stages.append("satellite")
    elif mode == "darkstar":
        stages.append("darkstar")
    elif mode == "dust":
        stages.append("dust")
    elif mode == "planetary":
        stages.append("planetary")
    else:
        raise RuntimeError(f"Unknown mode: {mode}")

    nstages = max(1, len(stages))

    def stage_progress_adapter(stage_index: int):
        stage_base = int(100 * stage_index / nstages)
        stage_next = int(100 * (stage_index + 1) / nstages)
        stage_span = max(1, stage_next - stage_base)

        def _cb(done: int, total: int):
            if progress_cb is None:
                return True
            if total <= 0:
                return progress_cb(stage_base, 100)
            pct = stage_base + int(stage_span * (done / total))
            return progress_cb(pct, 100)
        return _cb

    for i, stage in enumerate(stages):
        prog = stage_progress_adapter(i)
        shield = None
        if stage == "darkstar" and bool(preset.get("protect_galaxies", False)):
            _get_darkstar()         # the Linux / PixInsight library-path fix, before Qt loads
            from PyQt6.QtCore import QCoreApplication
            if not QCoreApplication.organizationName():     # the command line: use the app's own settings and data folder
                from setiastro.saspro.plate_solve_cli import QT_APP, QT_DOMAIN, QT_ORG
                QCoreApplication.setOrganizationName(QT_ORG)
                QCoreApplication.setOrganizationDomain(QT_DOMAIN)
                QCoreApplication.setApplicationName(QT_APP)
            from setiastro.saspro.galaxy_protect import Shield
            shield = Shield(headers=[header] if header is not None else [])

            def _say(line):
                print(f"[Dark Star] {line}", flush=True)

        if ai5 and stage in ("sharpen", "denoise", "dust", "darkstar", "superres", "planetary"):
            # Cosmic Clarity 5: the run path the Cosmic Clarity dialog uses (ai5_engine.run_stage).
            # A mono image goes in as mono, as the models were tested.
            if stage == "darkstar":
                _get_darkstar()     # the Linux / PixInsight library-path fix, before Qt loads
            from setiastro.saspro.cosmicclarity_engines import ai5_engine
            stop5 = [False]

            def _prog5(done, total, _prog=prog, _stop=stop5):
                if _prog(int(done), int(total)) is False:
                    _stop[0] = True

            given5 = out[..., 0] if was_mono else out
            res5, _second5, _note5 = ai5_engine.run_stage(
                stage, given5 if shield is None else shield.take(given5, _say), preset, use_gpu=use_gpu,
                progress=_prog5, cancelled=lambda _stop=stop5: _stop[0])
            res5 = np.asarray(res5, dtype=np.float32)
            if shield is not None:
                res5 = shield.put_back(res5)
            if stage == "darkstar" and extras is not None and bool(preset.get("show_extracted_stars", False)):
                # The stars-only image as Remove Stars makes it: Dark Star's own math for the mode.
                from setiastro.saspro.cosmicclarity_engines.darkstar_engine import _compute_stars_only
                src5 = np.asarray(out[..., 0] if was_mono else out, dtype=np.float32)
                extras["stars_only"] = _compute_stars_only(
                    src5.reshape(res5.shape), res5, str(preset.get("darkstar_mode", "unscreen")))
            out = np.repeat(res5[..., None], 3, axis=2) if res5.ndim == 2 else res5

        elif stage == "sharpen":
            out = sharpen_rgb01(
                out,
                sharpening_mode=str(preset.get("sharpening_mode", "Both")),
                stellar_amount=float(preset.get("stellar_amount", 0.5)),
                nonstellar_amount=float(preset.get("nonstellar_amount", 0.5)),
                nonstellar_strength=float(preset.get("nonstellar_psf", 3.0)),
                auto_detect_psf=bool(preset.get("auto_psf", True)),
                separate_channels=bool(preset.get("sharpen_channels_separately", False)),
                use_gpu=use_gpu,
                chunk_size=chunk_size,
                overlap=overlap,
                temp_stretch=bool(preset.get("temp_stretch", False)),
                target_median=float(preset.get("target_median", 0.25)),
                stellar_correct_mode=str(preset.get("stellar_correct_mode", "sharpen_only")),
                correct_model_version=str(preset.get("correct_model_version", "V2 (latest)")),
                correct_conservative=bool(preset.get("correct_conservative", False)),
                execution_mode=str(preset.get("sharpen_execution_mode", preset.get("execution_mode", "auto"))),
                batch_size_override=int(preset.get("sharpen_batch_size_override", preset.get("batch_size_override", 0))),
                progress_cb=prog,
            )

        elif stage == "denoise":
            out = denoise_rgb01(
                out,
                denoise_strength=float(preset.get("denoise_luma", 0.5)),
                denoise_mode=str(preset.get("denoise_mode", "full")),
                separate_channels=bool(preset.get("separate_channels", False)),
                color_denoise_strength=float(preset.get("denoise_color", 0.5)),
                use_gpu=use_gpu,
                lite=bool(preset.get("denoise_lite", False)),
                walking=bool(preset.get("denoise_walking", False)),
                chunk_size=chunk_size,
                overlap=overlap,
                temp_stretch=bool(preset.get("temp_stretch", False)),
                target_median=float(preset.get("target_median", 0.25)),
                progress_cb=prog,
            )
        elif stage == "superres":
            out = superres_rgb01(
                out,
                scale=int(preset.get("scale", 2)),
                use_gpu=True,
                progress_cb=prog,
            )

        elif stage == "satellite":
            # "ai_version": "AI5" = the Cosmic Clarity 5 satellite model. A preset names its
            # generation, as for every other stage: nothing is chosen for it here.
            # Released 2026-12-20 (ai5_satellite.RELEASED, model set 5.4.0). While that switch is off
            # the satellite step is AI4's whatever the preset's generation says.
            sat_engine = "AI4"
            if ai5:
                from setiastro.saspro.cosmicclarity_engines import ai5_engine, ai5_satellite
                if ai5_satellite.dev_checkpoint():
                    sat_engine = "AI5"
                elif ai5_satellite.RELEASED:
                    _ok5, _why5 = ai5_engine.ready((ai5_satellite.SAT_MODEL,))
                    if not _ok5:
                        raise RuntimeError("Cosmic Clarity: " + _why5)
                    sat_engine = "AI5"
            models = get_satellite_models(use_gpu=use_gpu, status_cb=lambda _: None,
                                          engine=sat_engine)

            def sat_prog(done: int, total: int):
                if progress_cb is None:
                    return True
                if total <= 0:
                    return progress_cb(0, 100)
                return prog(done, total)

            out, detected = satellite_remove_image(
                # AI5: a mono image goes in as mono (a raw one-shot-colour mosaic is recognised
                # from the single plane), as the model was tested.
                out[..., 0] if (sat_engine == "AI5" and was_mono) else out,
                models=models,
                mode=str(preset.get("sat_mode", "full")).lower(),
                clip_trail=bool(preset.get("sat_clip_trail", True)),
                sensitivity=float(preset.get("sat_sensitivity", 0.10)),
                progress_cb=sat_prog,
            )
            out = np.asarray(out, dtype=np.float32)
            if out.ndim == 3 and out.shape[2] == 1:
                out = np.repeat(out, 3, axis=2)         # back to this function's three-plane form

            if bool(preset.get("sat_skip_save", False)) and not detected:
                # Signal to the file-level runner that we should skip writing output
                raise _SkipSaveSignal("No satellite trail detected — skip save requested.")

        elif stage == "darkstar":
            def ds_prog(done: int, total: int, _stage: str):
                if progress_cb is None:
                    return
                if total <= 0:
                    progress_cb(0, 100)
                    return
                prog(done, total)

            darkstar_starless_from_array = _get_darkstar()
            starless, _stars_only, _was_mono_engine = darkstar_starless_from_array(
                out if shield is None else shield.take(out, _say),
                use_gpu=use_gpu,
                chunk_size=int(preset.get("chunk_size", preset.get("stride", 512))),
                overlap_frac=float(preset.get("overlap_frac", 0.125)),
                mode=str(preset.get("darkstar_mode", "unscreen")),
                processing_path=str(preset.get("processing_path", "hybrid_luma_color")),
                output_stars_only=bool(preset.get("show_extracted_stars", False)),
                edge_padding=int(preset.get("edge_padding", 64)),
                compatibility_mode=bool(preset.get("compatibility_mode", False)),
                progress_cb=ds_prog,
                status_cb=lambda _msg: None,
            )
            if shield is not None and shield.light is not None:
                from setiastro.saspro.cosmicclarity_engines.darkstar_engine import _compute_stars_only
                starless = shield.put_back(starless)
                if _stars_only is not None:
                    _stars_only = _compute_stars_only(out, starless, str(preset.get("darkstar_mode", "unscreen")))
            out = starless
            if extras is not None and _stars_only is not None:
                extras["stars_only"] = _stars_only

    out = np.asarray(out, dtype=np.float32)
    out = np.clip(out, 0.0, 1.0)
    out = _back_to_mono_if_needed(out, was_mono)
    if extras is not None and extras.get("stars_only") is not None:
        st = np.clip(np.asarray(extras["stars_only"], dtype=np.float32), 0.0, 1.0)
        if st.ndim == 3 and (st.shape[2] == 1 or was_mono):
            st = np.ascontiguousarray(st[..., 0])
        extras["stars_only"] = st
    return out


def _infer_format_from_path(p: str, fallback: str = "tif") -> str:
    ext = (Path(p).suffix or "").lower().lstrip(".")
    if ext in ("tif", "tiff"):
        return "tif"
    if ext in ("fit", "fits"):
        return "fits"
    if ext in ("jpg", "jpeg"):
        return "jpg"
    if ext in ("png", "xisf"):
        return ext
    return fallback


def _header_after_super_res(hdr, in_shape, out_shape):
    """`hdr` carried over to an image N times larger (WCS refit when solved,
    binning / pixel size / scale cards). Unchanged for any other size."""
    try:
        ih, iw = in_shape[:2]
        oh, ow = out_shape[:2]
        if hdr is None or (ih, iw) == (oh, ow) or ih <= 0 or iw <= 0:
            return hdr
        s = ow / iw
        if abs(oh / ih - s) > 1e-9 or abs(s - round(s)) > 1e-9:
            return hdr
        M = np.array([[s, 0.0, (s - 1.0) / 2.0],      # cv2.resize's pixel centres
                      [0.0, s, (s - 1.0) / 2.0],
                      [0.0, 0.0, 1.0]])
        from setiastro.saspro.wcs_update import metadata_after_geometry
        meta = metadata_after_geometry({"original_header": hdr}, M, in_shape, out_shape,
                                       step_name="Super Resolution")
        return meta.get("original_header", hdr)
    except Exception as e:
        print(f"[CC] Super Resolution header update failed: {e}", flush=True)
        return hdr


def run_cosmicclarity_on_file(
    input_path: str,
    output_path: str,
    preset: dict,
    *,
    progress_cb: ProgressCB = None,
    row_order: str = "source",
) -> None:
    """`row_order`: the FITS output's row order, "source" (the input's own, as
    Save As's "Same as source"), "top-down" or "bottom-up"."""
    img, hdr, bd, mono = load_image(input_path)
    if img is None:
        raise RuntimeError(f"Failed to load: {input_path}")
    top = float(np.nanmax(img))
    if top > 1.0:
        # A floating-point file may hold 0..65535 (ASTAP, DeepSkyStacker). Without this the run clips it to pure white.
        _get_darkstar()         # the Linux / PixInsight library-path fix, before Qt loads
        from setiastro.saspro.doc_manager import _normalize_image_01
        img = _normalize_image_01(img)
        print(f"[CC] Pixel values go up to {top:g}: scaled to 0..1, as SASpro does when it opens the file.", flush=True)
    src_bottom_up = header_loaded_bottom_up(hdr)

    extras: dict = {}
    try:
        out = run_cosmicclarity_on_array(img, preset, progress_cb=progress_cb, extras=extras, header=hdr)
    except _SkipSaveSignal as e:
        print(f"[Satellite] {e} Output not written.", flush=True)
        return

    out_mono = mono or (out.ndim == 2)

    # Prefer output extension; if user gave no extension, fall back to input extension
    fmt = _infer_format_from_path(output_path, fallback=_infer_format_from_path(input_path, "tif"))

    # Preserve bit depth when reasonable (TIFF honors it; FITS honors too in your save_image)
    bit_depth = bd  # e.g. "8-bit", "16-bit", "32-bit floating point", etc.

    # Super Resolution: the header's WCS and pixel cards describe the old pixels.
    hdr = _header_after_super_res(hdr, np.asarray(img).shape, np.asarray(out).shape)

    bottom_up, hdr = fits_row_order_for_save(
        row_order, source_bottom_up=src_bottom_up, is_fits=(fmt == "fits"), header=hdr)

    save_image(
        out,
        output_path,
        fmt,
        bit_depth=bit_depth,
        original_header=hdr,
        is_mono=out_mono,
        fits_bottom_up=bottom_up,
    )

    # Dark Star with --show-extracted-stars: the stars-only image goes beside the output, named as
    # Remove Stars names its stars document ("<output name>_stars"), same format and bit depth.
    stars = extras.get("stars_only")
    if stars is not None:
        op = Path(output_path)
        stars_path = str(op.with_name(op.stem + "_stars" + op.suffix))
        save_image(
            stars,
            stars_path,
            fmt,
            bit_depth=bit_depth,
            original_header=hdr,
            is_mono=mono or (stars.ndim == 2),
            fits_bottom_up=bottom_up,
        )
        print(f"[Dark Star] Stars-only image written to: {stars_path}", flush=True)
