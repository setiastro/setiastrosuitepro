# src/setiastro/saspro/tool_cores/abe.py
"""
Automatic Background Extraction as a function: float image in, corrected image out.

This is the headless ABE the command line, shortcuts and drops run: automatic
(or given) sample points, exclusion polygons only when the preset carries them
(a View Bundle run's stop before each image), optional multiscale gradient
refinement. The fit (`run_abe`), the starless estimate and the gradient stage
(`gradient_refine`) are shared with the ABE dialog's threaded pipeline, which adds
exclusion polygons, the preview cache, the structure document and luma refinement
around them (all in `abe_compute`, which the dialog's worker calls; the dialog keeps only
the UI and still commits through its own code, its undo metadata and replay record
differing from the headless ones).

What the core cannot return as pixels comes back in `tc.info`:
  background  the background model (for the optional extra document)
  pc_info     the numbers the run used (for the process console)
  structure_map, mad_mask  the dialog's optional troubleshooting maps (None otherwise)
`run_on_document` is the thin adapter around the core: replay record, active
mask, the commit through apply_result, and the extra background document.
"""
from __future__ import annotations

import os

import numpy as np

from setiastro.saspro.ops.tool_registry import Param, ToolContext, ToolSpec, register

from setiastro.saspro.tool_specs.abe import DECL, PARAMS   # noqa: E402  (the declaration; no heavy imports)


# ---------- multiscale preset parsing ----------
def parse_multiscale_preset(p: dict) -> dict | None:
    """
    Pull the multiscale config out of a preset dict, sanitized, or None when
    the feature is absent/disabled. Declarative (read straight from the
    preset), so it's available BEFORE abe_run runs, which is what lets us
    record it in the Replay params up front.
    """
    _ms = p.get("multiscale", None)
    if not isinstance(_ms, dict) or not bool(_ms.get("enabled", False)):
        return None
    band_lo = int(np.clip(_ms.get("band_lo", 6), 0, 11))
    band_hi = int(np.clip(_ms.get("band_hi", 8), 0, 11))
    if band_hi < band_lo:
        band_lo, band_hi = band_hi, band_lo
    return {
        "enabled": True,
        "darkstar": bool(_ms.get("darkstar", True)),
        "band_lo": band_lo,
        "band_hi": band_hi,
        "include_residual": bool(_ms.get("include_residual", False)),
        "strength": float(np.clip(_ms.get("strength", 1.0), 0.0, 1.0)),
        "protect_k": float(np.clip(_ms.get("protect_k", 3.0), 1.0, 5.0)),
        "smooth_px": float(np.clip(_ms.get("smooth_px", 2.0), 0.0, 10.0)),
        "feather_pct": float(np.clip(_ms.get("feather_pct", 10.0), 0.0, 50.0)),  # 0 => off
        "sigblur_px": float(np.clip(_ms.get("sigblur_px", 8.0), 0.0, 50.0)),
    }


def resolve_params(preset: dict | None) -> dict:
    """The full parameter set a preset means (clamped as the headless run always did)."""
    p = dict(preset or {})
    correction_mode = str(p.get("correction_mode", "subtract")).lower()
    if correction_mode not in ("subtract", "divide"):
        correction_mode = "subtract"
    out = {
        # degree 0 (RBF-only) is allowed, to match the dialog
        "degree": int(np.clip(p.get("degree", 2), 0, 6)),
        "samples": int(np.clip(p.get("samples", 120), 20, 100000)),
        "downsample": int(np.clip(p.get("downsample", 4), 1, 64)),
        "patch": int(np.clip(p.get("patch", 15), 5, 151)),
        "rbf": bool(p.get("rbf", True)),
        "rbf_smooth": float(p.get("rbf_smooth", 1.0)),     # dialog default = 100 x 0.01 = 1.0
        "seed": int(p.get("seed", 42)),
        "make_background_doc": bool(p.get("make_background_doc", False)),
        "correction_mode": correction_mode,
    }
    if "manual_sample_count" in p:
        out["manual_sample_count"] = int(p["manual_sample_count"])
    ms_cfg = parse_multiscale_preset(p)
    if ms_cfg is not None:
        out["multiscale"] = ms_cfg
    return out


def manual_points_for(preset: dict | None, hw: tuple[int, int]):
    """
    Manual sample points (optional), filtered to the image bounds. JSON round-trips
    as [[x,y],...]. abe_run expects FULL-IMAGE pixel coords; None => auto-sample.
    If filtering leaves nothing (e.g. dropped on a much smaller image), fall back
    to auto-sampling.
    """
    _mp = (preset or {}).get("manual_points", None)
    if _mp is None or len(_mp) == 0:
        return None
    mp_arr = np.asarray(_mp, dtype=np.int32)
    if mp_arr.ndim == 2 and mp_arr.shape[1] == 2 and len(mp_arr) > 0:
        H, W = hw
        keep = (
            (mp_arr[:, 0] >= 0) & (mp_arr[:, 0] < W) &
            (mp_arr[:, 1] >= 0) & (mp_arr[:, 1] < H)
        )
        mp_arr = mp_arr[keep]
        return mp_arr if len(mp_arr) > 0 else None
    return None


def exclusion_mask_for(preset: dict | None, hw: tuple[int, int]):
    """
    The exclusion mask a preset's "exclusion_polygons" mean on an image of size hw
    (True = sample, False = excluded), or None when it carries no area that covers a
    pixel. Each area is [[x, y], ...] in full-image pixels; a View Bundle run's stop
    before each image (abe_exclusion_prompt.py) is what puts them there.

    The ADBE dialog's _build_exclusion_mask rules: vertices rounded to whole pixels,
    an area needs 3 distinct vertices, and each area is filled on its own so where
    two overlap the overlap stays excluded (one fillPoly call would cancel it).
    """
    polys = (preset or {}).get("exclusion_polygons")
    if not polys:
        return None
    import cv2
    H, W = int(hw[0]), int(hw[1])
    mask = np.ones((H, W), dtype=np.uint8)
    for poly in polys:
        try:
            pts = np.rint(np.asarray(poly, dtype=np.float64)).astype(np.int32).reshape(-1, 2)
        except Exception:
            continue
        if len(pts) < 3 or np.unique(pts, axis=0).shape[0] < 3:
            continue
        cv2.fillPoly(mask, [pts], 0)
    if not (mask == 0).any():
        return None
    return mask.astype(bool)


def replay_params(preset: dict | None, hw: tuple[int, int]) -> dict:
    """What Replay stores: the resolved parameters plus the count of manual points used."""
    p = resolve_params(preset)
    mp = manual_points_for(preset, hw)
    params = {k: p[k] for k in ("degree", "samples", "downsample", "patch", "rbf", "rbf_smooth",
                                "seed", "make_background_doc", "correction_mode")}
    # Replay stores the count only (matches the dialog's _do_apply). The
    # shortcut payload itself carries the full point list via the preset,
    # so shortcut round-trip keeps exact points; "replay last" auto-samples.
    params["manual_sample_count"] = int(len(mp)) if mp is not None else 0
    # Carry multiscale config into the Replay record when enabled (keeps legacy
    # presets byte-identical when off).
    if "multiscale" in p:
        params["multiscale"] = dict(p["multiscale"])
    return params


def run_abe(src01: np.ndarray, *, degree: int, num_samples: int, downsample: int, patch_size: int,
            use_rbf: bool, rbf_smooth: float, correction_mode: str, seed: int,
            exclusion_mask=None, manual_points=None, progress_cb=None, info: dict | None = None):
    """
    The background fit shared by the headless run and the dialog: `abe_run` with a
    seeded generator (a negative seed means an unseeded one). Returns (corrected, background).
    """
    from setiastro.saspro.abe_engine import abe_run
    rng = np.random.default_rng(seed if seed >= 0 else None)
    return abe_run(
        src01,
        degree=degree, num_samples=num_samples, downsample=downsample,
        patch_size=patch_size, use_rbf=use_rbf, rbf_smooth=rbf_smooth,
        exclusion_mask=exclusion_mask,
        return_background=True,
        progress_cb=progress_cb,
        manual_points=manual_points,
        correction_mode=correction_mode,
        rng=rng,
        info=info if info is not None else {},
    )


def starless_for_estimate(corrected: np.ndarray, progress_cb, status_cb):
    """
    The star-removed copy the multiscale stage estimates its gradient on (DarkStar), or None
    when DarkStar returns nothing. Failures raise; each caller words its own message.
    """
    from setiastro.saspro.remove_stars import darkstar_starless_from_array
    est_in = np.clip(np.asarray(corrected, dtype=np.float32), 0.0, 1.0)
    starless, _stars, _mono = darkstar_starless_from_array(
        est_in, use_gpu=True, progress_cb=progress_cb, status_cb=status_cb)
    return starless


def gradient_refine(corrected: np.ndarray, *, estimate_from, mask_from, band_lo: int, band_hi: int,
                    include_residual: bool, strength: float, protect_k: float, protect_grow: int,
                    protect_blur_px: float, smooth_px: float, feather_frac: float,
                    progress_cb=None, info: dict | None = None, **extra):
    """
    The multiscale multiplicative-gradient stage shared by the headless run and the dialog.
    `extra` is passed straight to `multiscale_gradient_correct` (the dialog's protect_blend_mask,
    channels, return_extras, return_debug); the headless run uses none of them.
    """
    from setiastro.saspro.abe_multiscale_gradient import multiscale_gradient_correct
    return multiscale_gradient_correct(
        corrected,
        estimate_from=estimate_from,
        mask_from=mask_from,
        layers=max(band_hi + 1, 9),
        base_sigma=1.0,
        band_lo=band_lo,
        band_hi=band_hi,
        include_residual=include_residual,
        strength=strength,
        protect_k=protect_k,
        protect_grow=protect_grow,
        gradient_smooth_px=smooth_px,
        protect_feather_frac=feather_frac,
        protect_blur_px=protect_blur_px,
        progress_cb=progress_cb,
        info=info,
        **extra,
    )


class ABECancelled(BaseException):
    """Raised at a checkpoint once `tc.progress` returned False.

    BaseException on purpose: the multiscale and DarkStar stages have `except Exception`
    fallbacks that must not swallow a cancel."""


def _tr(text: str) -> str:
    try:
        from PyQt6.QtCore import QCoreApplication
        return QCoreApplication.translate("ABE", text)
    except Exception:
        return text


def abe_compute(image: np.ndarray, params: dict, tc: ToolContext, *, exclusion_mask=None,
                want_structure: bool = False, want_debug: bool = False) -> np.ndarray:
    """
    The whole ABE run, headless and dialog alike: the background fit, then the optional
    multiscale gradient stage. `image` is used as given (the caller clips or not).

    params  `resolve_params(preset)` plus "manual_points" (an int array or None). Its
            "multiscale" dict (or absent) may also carry "protect_grow" (6), "channels"
            ("rgb"|"luma"), "disable_protect" (False); its "strength" is a fraction.
    exclusion_mask  True = sample, False = excluded (the dialog's polygons); the excluded
            region is also composited back from the source after the multiscale stage.
    want_structure / want_debug  also produce the structure map / the MAD map.

    Through `tc`:
      tc.progress(0, 0) -> False cancels (ABECancelled is raised at the next checkpoint);
      tc.settings["status"](msg)  status text, called at each checkpoint (may be absent);
      tc.settings["dbg_log"](msg) debug lines (absent = silent); tc.log(msg) for the log.
    Results in tc.info: "background", "pc_info" (an existing dict is filled in place),
    "structure_map" and "mad_mask" (None unless asked for and produced).
    """
    status = tc.settings.get("status")
    dbg_log = tc.settings.get("dbg_log")

    def _dbg(msg):
        if dbg_log is not None:
            dbg_log(msg)

    def _checkpoint(msg):
        if tc.progress(0, 0) is False:
            raise ABECancelled()
        if status is not None:
            status(str(msg))

    def _say(msg):                      # status text that never cancels
        if status is not None:
            try:
                status(msg)
            except Exception:
                pass

    ms_cfg = params.get("multiscale")
    structure_map = None
    mad_mask = None
    excl_mask = exclusion_mask
    if dbg_log is not None:
        if excl_mask is None:
            _dbg("_run_abe: excl_mask=None (polynomial + multiscale will "
                 "run on the WHOLE frame, no protected zones).")
        else:
            _dbg(f"_run_abe: excl_mask received, shape={np.asarray(excl_mask).shape}, "
                 f"dtype={np.asarray(excl_mask).dtype}, "
                 f"excluded(False)={int((~np.asarray(excl_mask, dtype=bool)).sum())} px.")

    run_info = tc.info.setdefault("pc_info", {})   # what the run used, for the process console
    corrected, bg = run_abe(
        image,
        degree=params["degree"], num_samples=params["samples"], downsample=params["downsample"],
        patch_size=params["patch"], use_rbf=params["rbf"], rbf_smooth=params["rbf_smooth"],
        correction_mode=params["correction_mode"], seed=int(params["seed"]),
        exclusion_mask=excl_mask, manual_points=params.get("manual_points"),
        progress_cb=_checkpoint,
        info=run_info,
    )

    # --- Stage 2: optional multiscale multiplicative-gradient refinement ---
    # Runs AFTER the normal (additive/smooth) background removal, on a starless copy
    # when DarkStar is on; the correction composes with the first stage.
    if ms_cfg is not None and corrected is not None:
        try:
            band_lo = int(ms_cfg["band_lo"])
            band_hi = int(ms_cfg["band_hi"])
            if band_hi < band_lo:
                band_lo, band_hi = band_hi, band_lo
            strength = float(ms_cfg["strength"])

            # "Disable signal protection" means "no mask at all" (k=inf, no dilation,
            # no blur): for halo-dominated frames where even k=20 still protects the halos.
            if bool(ms_cfg.get("disable_protect", False)):
                protect_k = float("inf")
                protect_grow = 0
                sig_blur = 0.0
            else:
                protect_k = float(ms_cfg["protect_k"])
                protect_grow = int(ms_cfg.get("protect_grow", 6))
                sig_blur = float(ms_cfg["sigblur_px"])

            grad_smooth = float(ms_cfg["smooth_px"])
            excl_feather_frac = float(ms_cfg["feather_pct"]) / 100.0   # 0 => off
            include_residual = bool(ms_cfg["include_residual"])
            use_darkstar = bool(ms_cfg["darkstar"])
            # "rgb" estimates per channel so a colour-selective gradient is visible to
            # the band model; "luma" is the single-plane estimate (narrowband data).
            channels_mode = ms_cfg.get("channels", "rgb")

            # The protection mask is built on the STAR-INCLUSIVE image (post-ADBE,
            # pre-star-removal); the gradient BAND is estimated on the starless copy.
            mask_from = corrected
            estimate_from = corrected
            if use_darkstar:
                _checkpoint(_tr("Multiscale: removing stars (DarkStar)…"))

                def _ds_status(msg):
                    _say(_tr("Multiscale/DarkStar: {0}").format(msg))
                    try:
                        tc.log(f"[Multiscale/DarkStar] {msg}")
                    except Exception:
                        pass

                def _ds_prog(done, total, stage=""):
                    _say(_tr("Multiscale/DarkStar: {0} {1}/{2}").format(stage, done, total))
                    # False asks DarkStar to stop (cancelled / re-run).
                    return tc.progress(done, total) is not False

                try:
                    starless = starless_for_estimate(corrected, _ds_prog, _ds_status)
                    if starless is not None:
                        estimate_from = starless
                        _say(_tr("Multiscale: DarkStar starless ready."))
                        tc.log("[Multiscale] DarkStar star removal succeeded; "
                               "estimating gradient on starless image.")
                    else:
                        _say(_tr("Multiscale: DarkStar returned None; "
                                 "estimating on corrected image."))
                except Exception as e:
                    import logging
                    msg = f"Multiscale: DarkStar run FAILED: {e}"
                    _say(msg)
                    tc.log(msg.splitlines()[0] + "; estimating on corrected image.")
                    logging.getLogger(__name__).debug("DarkStar failure", exc_info=True)

            # Exclusion polygons protect their region at APPLY time only: the gradient
            # runs everywhere, but these pixels are composited straight from the original.
            # excl_mask is True=sample / False=excluded, so keep-original is ~excl_mask.
            protect_blend = None
            if excl_mask is not None:
                try:
                    protect_blend = (~np.asarray(excl_mask, dtype=bool)).astype(np.float32)
                    kept = int(protect_blend.sum())
                    if not protect_blend.any():
                        _dbg("_run_abe/multiscale: protect_blend from excl_mask "
                             "is ALL ZERO (nothing to keep) → setting None.")
                        protect_blend = None
                    else:
                        _dbg(f"_run_abe/multiscale: protect_blend built — "
                             f"shape={protect_blend.shape}, keep-original px={kept} "
                             f"({100.0*kept/protect_blend.size:.2f}%).")
                except Exception as e:
                    _dbg(f"_run_abe/multiscale: protect_blend build FAILED ({e}) → None.")
                    protect_blend = None
            else:
                _dbg("_run_abe/multiscale: excl_mask is None → "
                     "protect_blend=None (galaxy will NOT be protected in refinement).")

            _pre = corrected
            _dbg(f"_run_abe/multiscale: CALLING multiscale_gradient_correct — "
                 f"protect_blend_mask={'None' if protect_blend is None else f'{int(np.asarray(protect_blend).sum())} keep px'}, "
                 f"feather_frac={excl_feather_frac:.3f}, channels={channels_mode}, "
                 f"band={band_lo}-{band_hi}, protect_k={protect_k}.")
            _ms_result = gradient_refine(
                corrected,
                estimate_from=estimate_from,
                mask_from=mask_from,
                band_lo=band_lo,
                band_hi=band_hi,
                include_residual=include_residual,
                strength=strength,
                protect_k=protect_k,
                protect_grow=protect_grow,
                protect_blur_px=sig_blur,
                protect_blend_mask=protect_blend,
                smooth_px=grad_smooth,
                feather_frac=excl_feather_frac,
                channels=channels_mode,
                return_extras=want_structure,
                return_debug=want_debug,
                progress_cb=(lambda m: _checkpoint(_tr("Multiscale: {0}").format(m))),
                info=run_info.setdefault("ms", {}),
            )

            # Unpack per the (return_extras, return_debug) return shapes:
            #   extras & debug -> (corr, grad, feather, mad); extras only -> (corr, grad, feather)
            #   debug only -> (corr, mad); neither -> corr
            _grad_map = None
            _feather_m = None
            if want_structure and want_debug:
                corrected, _grad_map, _feather_m, mad_mask = _ms_result
            elif want_structure:
                corrected, _grad_map, _feather_m = _ms_result
            elif want_debug:
                corrected, mad_mask = _ms_result
            else:
                corrected = _ms_result

            if want_structure:
                try:
                    gm = np.asarray(_grad_map, dtype=np.float32)
                    # Paint the median of the structure map inside the exclusion
                    # (feathered), like a mask blend: struct = (1-m)*struct + m*median(struct),
                    # so the protected region shows flat "nothingness".
                    if _feather_m is not None:
                        m = np.asarray(_feather_m, dtype=np.float32)
                        if m.ndim == 3:
                            m = m[..., 0]
                        if m.shape[:2] != gm.shape[:2]:
                            yi = np.linspace(0, m.shape[0]-1, gm.shape[0]).astype(np.int32)
                            xi = np.linspace(0, m.shape[1]-1, gm.shape[1]).astype(np.int32)
                            m = m[yi][:, xi]
                        m = np.clip(m, 0.0, 1.0)
                        # A per-channel (H, W, 3) map is painted plane by plane: each channel
                        # has its own median and the 2D feather would not broadcast.
                        if gm.ndim == 3:
                            for c in range(gm.shape[2]):
                                g_med_c = (float(np.median(gm[..., c]))
                                           if gm[..., c].size else 1.0)
                                gm[..., c] = (gm[..., c] * (1.0 - m)
                                              + g_med_c * m)
                        else:
                            g_med = float(np.median(gm)) if gm.size else 1.0
                            gm = gm * (1.0 - m) + g_med * m
                    structure_map = gm.astype(np.float32, copy=False)
                except Exception:
                    structure_map = None
            # sanity: how much did the stage actually change the image?
            try:
                _diff = float(np.mean(np.abs(corrected.astype(np.float32) - _pre.astype(np.float32))))
                run_info.setdefault("ms", {}).update(
                    mean_abs_delta=_diff, strength=strength, protect_k=protect_k,
                    protect_grow=protect_grow, sig_blur=sig_blur, smooth=grad_smooth,
                    residual=include_residual, channels_mode=channels_mode,
                    estimate=("starless" if estimate_from is not _pre else "corrected"))
                tc.log(
                    f"[Multiscale] stage applied: band={band_lo}-{band_hi}, "
                    f"strength={strength:.2f}, protect_k={protect_k:.1f}, "
                    f"residual={include_residual}, "
                    f"mean|Δ|={_diff:.6g} "
                    f"(estimate={'starless' if estimate_from is not _pre else 'corrected'})"
                )
            except Exception:
                pass
        except Exception as e:
            import traceback
            msg = f"Multiscale refinement FAILED: {e}"
            _say(msg + " — using base ABE result.")
            tc.log(msg + "\n" + traceback.format_exc())
            run_info["ms_failed"] = str(e)

    tc.info["background"] = bg
    tc.info["structure_map"] = structure_map
    tc.info["mad_mask"] = mad_mask
    return corrected


def core(image: np.ndarray, preset: dict, tc: ToolContext) -> np.ndarray:
    """Headless ABE: abe_compute with automatic (or given) points, and the preset's
    exclusion areas when it carries any (none from a plain drop or the command line)."""
    p = resolve_params(preset)
    src01 = np.clip(np.asarray(image).astype(np.float32, copy=False), 0.0, 1.0)
    p["manual_points"] = manual_points_for(preset, src01.shape[:2])
    ms = p.get("multiscale")
    if ms is not None:
        p["multiscale"] = dict(ms, protect_grow=6)
    return abe_compute(src01, p, tc, exclusion_mask=exclusion_mask_for(preset, src01.shape[:2]))


core.resolve_params = resolve_params


def step_name(p: dict, masked: bool) -> str:
    p = resolve_params(p)
    return (
        f"ABE (deg={p['degree']}, samples={p['samples']}, ds={p['downsample']}, "
        f"patch={p['patch']}, rbf={'on' if p['rbf'] else 'off'}, s={p['rbf_smooth']:.3f})"
    )


def edit_metadata(p: dict, masked: bool, out, tc=None) -> dict:
    """The metadata ABE always recorded (the plain name, what it ran with, the mask)."""
    r = resolve_params(p)
    mid, mname = (tc.settings.get("mask_meta", (None, None)) if tc is not None else (None, None))
    n_areas = int(tc.settings.get("exclusion_areas", 0)) if tc is not None else 0
    return {
        "step_name": "ABE",
        "abe": {
            "degree": r["degree"],
            "samples": r["samples"],
            "downsample": r["downsample"],
            "patch": r["patch"],
            "rbf": r["rbf"],
            "rbf_smooth": r["rbf_smooth"],
            "correction_mode": r["correction_mode"],
            "manual_sample_count": int(r.get("manual_sample_count", 0)),
            # explicit marker for audit/history: areas come only from a bundle run's stops
            "exclusion": f"{n_areas} area(s)" if n_areas else "none",
            "multiscale": r.get("multiscale"),  # None when disabled
        },
        "masked": bool(mid),
        "mask_id": mid,
        "mask_name": mname,
        "mask_blend": "m*out + (1-m)*src",
    }


def describe(p: dict, tc: ToolContext, masked: bool) -> None:
    """Process-console lines for one Apply (the console lives with the dialog module)."""
    from setiastro.saspro.console_lines import _describe_abe
    r = resolve_params(p)
    _describe_abe(tc.info.get("pc_info", {}), tc.info.get("background"),
                  {"abe": {"degree": r["degree"], "use_rbf": r["rbf"]}}, masked)


# ---------- the adapter around the core ----------
def _active_mask_layer(doc):
    mid = getattr(doc, "active_mask_id", None)
    if not mid: return None, None, None
    layer = getattr(doc, "masks", {}).get(mid)
    if layer is None: return None, None, None
    m = np.asarray(getattr(layer, "data", None))
    if m is None or m.size == 0: return None, None, None
    m = m.astype(np.float32, copy=False)
    if m.dtype.kind in "ui":
        m /= float(np.iinfo(m.dtype).max)
    else:
        mx = float(m.max()) if m.size else 1.0
        if mx > 1.0: m /= mx
    return np.clip(m, 0.0, 1.0), mid, getattr(layer, "name", "Mask")

def _resample_mask(mask: np.ndarray, out_hw: tuple[int,int]) -> np.ndarray:
    mh, mw = mask.shape[:2]
    th, tw = out_hw
    if (mh, mw) == (th, tw): return mask
    yi = np.linspace(0, mh - 1, th).astype(np.int32)
    xi = np.linspace(0, mw - 1, tw).astype(np.int32)
    return mask[yi][:, xi]


def _blend_mask_float(processed: np.ndarray, src: np.ndarray, mask) -> np.ndarray:
    """
    m*out + (1-m)*src in float [0..1], mono or RGB, clipped to [0, 1]: ABE's mask
    blend, used by the dialog (preview and Apply) and the headless run alike.
    mask=None -> processed unchanged.
    """
    if mask is None:
        return processed

    out = processed.astype(np.float32, copy=False)
    src = src.astype(np.float32, copy=False)

    # match HxW
    m = _resample_mask(mask, out.shape[:2])

    # channel reconcile
    if out.ndim == 2 and src.ndim == 3:
        out = out[..., None]
    if src.ndim == 2 and out.ndim == 3:
        src = src[..., None]

    if out.ndim == 3 and out.shape[2] == 3 and m.ndim == 2:
        m = m[..., None]

    blended = (m * out + (1.0 - m) * src).astype(np.float32, copy=False)
    # squeeze back to mono if we expanded
    if blended.ndim == 3 and blended.shape[2] == 1:
        blended = blended[..., 0]
    return np.clip(blended, 0.0, 1.0)


def _doc_image_float01(doc) -> np.ndarray | None:
    img = getattr(doc, "image", None)
    if img is None:
        return None
    arr = np.asarray(img)
    if arr.dtype.kind in "ui":
        return (arr.astype(np.float32) / np.iinfo(arr.dtype).max).clip(0.0, 1.0)
    return np.clip(arr.astype(np.float32, copy=False), 0.0, 1.0)


def run_on_document(main_window, doc, preset: dict | None = None) -> None:
    """
    Run ABE on `doc` with `preset`: remember it for Replay, run the core, blend the
    active mask, commit as one undo step, and (when asked) open the background model
    as a new document through main_window.docman.
    """
    from setiastro.saspro.ops.apply_result import apply_result

    p = dict(preset or {})
    src01 = _doc_image_float01(doc)
    if src01 is None:
        return
    params = replay_params(p, src01.shape[:2])

    # Remember this as the last headless command for Replay
    try:
        remember = getattr(main_window, "remember_last_headless_command", None)
        if remember is None:
            remember = getattr(main_window, "_remember_last_headless_command", None)
        if callable(remember):
            remember("abe", params, description="Automatic Background Extraction")
            try:
                if hasattr(main_window, "_log"):
                    main_window._log(
                        f"[Replay] ABE headless stored: command_id='abe', "
                        f"preset_keys={list(params.keys())}"
                    )
            except Exception:
                pass
    except Exception:
        # Do not block ABE if remembering fails
        pass

    def _log(msg):
        try:
            if hasattr(main_window, "_log"):
                main_window._log(msg)
        except Exception:
            pass

    mask, mid, mname = _active_mask_layer(doc)
    excl = exclusion_mask_for(p, src01.shape[:2])
    n_areas = len(p.get("exclusion_polygons") or []) if excl is not None else 0
    if n_areas:
        _log(f"[ABE] {n_areas} exclusion area(s), {int((~excl).sum())} px not sampled")
    tc = ToolContext(log=_log, settings={"mask_meta": (mid, mname), "exclusion_areas": n_areas})
    out = core(src01, p, tc)
    if out is not None and mask is not None:
        # the dialog's Apply: a colour result for a mono document is squeezed, then
        # blended toward the source and clipped to [0, 1]
        src_mono = src01.ndim == 2 or (src01.ndim == 3 and src01.shape[2] == 1)
        if out.ndim == 3 and out.shape[2] == 3 and src_mono:
            out = out[..., 0]
        out = _blend_mask_float(out, src01, mask)
    apply_result(doc, out, spec=SPEC, params=params, tc=tc, masked=bool(mid))

    bg = tc.info.get("background")
    if params["make_background_doc"] and bg is not None:
        dm = getattr(main_window, "docman", None)
        if dm is not None:
            base = os.path.splitext(doc.display_name())[0]
            meta_bg = {
                "bit_depth": "32-bit floating point",
                "is_mono": (bg.ndim == 2),
                "source": "ABE background (headless)",
                "from_step": step_name(params, mask is not None),
            }
            doc_bg = dm.open_array(bg.astype(np.float32, copy=False),
                                   metadata=meta_bg,
                                   title=f"{base}_ABE_BG")
            if hasattr(main_window, "_spawn_subwindow_for"):
                main_window._spawn_subwindow_for(doc_bg)


def _run(doc, p, ctx) -> None:
    """Command-line entry: check the points against the image, then run."""
    pts = p.get("manual_points")
    if pts is not None:
        h, w = np.asarray(doc.image).shape[:2]
        from setiastro.saspro.process_cli import _check_points
        _check_points(pts, "ABE --points", hi=(float(w - 1), float(h - 1)))
    # The background model, when asked for, arrives as a new document through
    # main.docman.open_array; the run writes it beside the output.
    run_on_document(ctx.main, doc, p)


SPEC = DECL.bind(core=core, step_name=step_name, describe=describe, edit_metadata=edit_metadata, run=_run)
