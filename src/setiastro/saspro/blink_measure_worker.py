# src/setiastro/saspro/blink_measure_worker.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""
Standalone, GUI-free SEP core for the Blink Comparator's frame metrics.

Why this exists: SEP (1.4.x) holds the GIL for the whole of sep.Background and
sep.extract, which are ~90% of a frame's measurement. Measured on a 36-core box,
8 threads ran either call at x0.9-1.0 of serial, so Blink's thread pool used one
core whatever its worker count. Running this function in ProcessPoolExecutor
children is what lets the metrics pass use every core, the same way
stacking_measure_worker does for the stacking suite.

It is deliberately import-light (numpy + sep only): no PyQt, no pyqtgraph, no
blink_comparator_pro. A spawned child imports this module and nothing else.

The body below is the SEP section of MetricsPanel._compute_one, moved here.
The one change is how SEP's pixel stack is sized (extract_small_first), which
is a speed/memory change, not a result change. The thread path calls this
same function in-process, so both paths run identical code. (SEP 1.4.1 itself
is not perfectly repeatable: re-extracting the same frame can shift a few
deblended objects' shapes, ~0.005% on median FWHM, depending on call history.)

Returns ``(fwhm_ds, ecc, star_cnt, noise, patch, trail, stars_xy)`` for Grade /
Pre-flag: noise (SEP globalrms), patchiness (std/median of the RMS map), and
high-end trail (80th-percentile eccentricity). ``stars_xy`` is the brightest
STARS_KEPT detections' (x, y), brightest first, for Blink's Align Stars: the
catalogue is already here, so keeping positions costs nothing.
"""
from __future__ import annotations

import numpy as np

# SEP's pixel stack is allocated -- and touched -- on every extract call, so
# its size is a per-frame cost. Blink used 20M: ~800 MB per call, 324 ms of a
# ~650 ms frame, and with one call per core at once it saturated memory
# bandwidth (36 processes ran each frame 4x slower than one did). The stack's
# size only changes a result when it OVERFLOWS, which SEP reports as an error,
# so sep_tiled.extract_small_first raises it to 1M first and, on overflow,
# retries the SAME threshold at the size of the frame, which cannot overflow.
# Same answer as an unlimited stack. It only ever RAISES the stack: it is
# process-global, and lowering it under another tool in a GUI thread would
# make that tool overflow. (A fresh worker process starts at SEP's 300k.)

# Star positions kept per frame for Align Stars. Matching uses the brightest
# 50; the rest let a refined fit find more pairs. 100 x 2 float32 is 800 bytes.
STARS_KEPT = 100


def _background_noise_and_patch(bkg) -> tuple[float, float]:
    """SEP globalrms and a patchiness score from the rms map."""
    try:
        gr = float(bkg.globalrms)
    except Exception:
        try:
            gr = float(np.nanmedian(np.asarray(bkg.rms(), dtype=np.float32)))
        except Exception:
            gr = float("nan")
    noise = float(gr) if np.isfinite(gr) and gr > 0 else float("nan")

    patch = float("nan")
    try:
        rms = np.asarray(bkg.rms(), dtype=np.float32)
        finite = np.isfinite(rms) & (rms > 0)
        if finite.any():
            med = float(np.median(rms[finite]))
            if med > 0:
                patch = float(np.std(rms[finite]) / med)
    except Exception:
        patch = float("nan")
    return noise, patch


def measure_ds(ds: np.ndarray):
    """
    SEP background + star extraction on the 2x-downsampled float32 frame.

    Returns ``(fwhm_ds, ecc, star_cnt, noise, patch, trail, stars_xy)`` with
    FWHM and star positions in downsampled pixels. When no catalogue is found,
    shape fields are NaN / 0, stars_xy is None, and noise/patch may still be
    set. Returns ``None`` only on total failure; SEP failures raise and the
    caller turns them into its "bad frame" values.
    """
    import sep
    from setiastro.saspro.sep_tiled import extract_small_first

    try:
        ds = np.ascontiguousarray(ds, dtype=np.float32)
        if ds.ndim != 2 or ds.size == 0:
            return None
        if not np.isfinite(ds).all():
            ds = np.nan_to_num(ds, nan=0.0, posinf=1.0, neginf=0.0).astype(
                np.float32, copy=False)

        bkg = sep.Background(ds)
        back = bkg.back()
        noise, patch = _background_noise_and_patch(bkg)
        err = noise if np.isfinite(noise) else None

        candidates = [
            (7.0, 4),
            (5.0, 4),
            (4.0, 3),
            (3.5, 2),
        ]
        sub = ds - back
        cat = None
        for thr, minarea in candidates:
            try:
                cat = extract_small_first(
                    sep, sub,
                    thresh=float(thr),
                    err=err,
                    minarea=int(minarea),
                    clean=True,
                    deblend_nthresh=32,
                )
            except Exception:
                cat = None
            if cat is not None and len(cat) > 0:
                break

        if cat is None or len(cat) == 0:
            return float("nan"), float("nan"), 0, noise, patch, float("nan"), None

        a = np.maximum(cat["a"].astype(np.float32, copy=False), 1e-12)
        b = np.maximum(cat["b"].astype(np.float32, copy=False), 0.0)

        sig = np.sqrt(a * b).astype(np.float32, copy=False)
        fwhm_ds = float(np.nanmedian(2.3548 * sig))

        q = np.clip(b / a, 0.0, 1.0)
        e_true = np.sqrt(np.maximum(0.0, 1.0 - q * q))
        ecc = float(np.nanmedian(e_true))
        trail = float(np.nanpercentile(e_true, 80))

        stars_xy = None
        try:
            flux = np.asarray(cat["flux"], dtype=np.float64)
            flux = np.where(np.isfinite(flux), flux, -np.inf)
            top = np.argsort(-flux, kind="stable")[:STARS_KEPT]
            xy = np.column_stack((np.asarray(cat["x"])[top],
                                  np.asarray(cat["y"])[top])).astype(np.float32)
            xy = xy[np.isfinite(xy).all(axis=1)]
            stars_xy = xy if len(xy) else None
        except Exception:
            stars_xy = None

        return fwhm_ds, ecc, int(len(cat)), noise, patch, trail, stars_xy
    except Exception:
        return None


#: Fraction of a frame's non-zero pixels allowed below the display/metrics
#: black point. The no-black-clip stretch takes its black point from the
#: frame minimum, and on raw subs that minimum is a cluster of dead pixels
#: (0.0 on one frame, 0.003 on the next): one cluster halved a frame's FWHM
#: and doubled its star count. 3e-5 clears the few hundred dead / cold pixels
#: of a full-size raw sub and sits ~4 sigma below the sky at 1:2.
BLACK_FLOOR_FRAC = 3e-5


def black_floor(image):
    """Raise every pixel to a robust black point before the no-black-clip
    stretch, so its frame minimum is the sky's low tail, not dead pixels.
    0.0 is no-data (registered borders, dead pixels) and never sets the
    black point. Per channel for colour. Returns the input untouched when
    there is too little non-zero data to judge. (Blink's display and
    metrics stretch; the Stacking Suite's analysis uses it through
    measure_linear_frame.)"""
    a = np.asarray(image, dtype=np.float32)
    planes = [a] if a.ndim == 2 else [a[..., c] for c in range(a.shape[2])]
    bps = []
    for ch in planes:
        s = ch[::2, ::2].ravel()
        s = s[np.isfinite(s) & (s > 0)]
        if s.size < 1000:
            bps.append(None)
            continue
        k = max(1, int(BLACK_FLOOR_FRAC * s.size))
        bps.append(np.float32(np.partition(s, k)[k]))
    if all(bp is None for bp in bps):
        return image
    out = a.copy()
    if out.ndim == 2:
        np.maximum(out, bps[0], out=out)
    else:
        for c, bp in enumerate(bps):
            if bp is not None:
                np.maximum(out[..., c], bp, out=out[..., c])
    return out


def sky_saturated(sky) -> bool:
    """A sky at the top of the range (full scale 1.0): no stars to measure.
    Stretched, such a frame is a field of noise blobs that keeps SEP busy for
    a minute (IC 2169 L_0238, dawn 12-19: 63 s) and finds nothing."""
    from setiastro.saspro.blink_frame_rules import SKY_SATURATED
    try:
        return float(sky) >= SKY_SATURATED
    except (TypeError, ValueError):
        return False


def _plain(x):
    """numpy scalars / tuples to plain Python, for a JSON cache."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return [_plain(v) for v in x.tolist()]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x)
    return x


def measure_linear_frame(lin, scale: float = 2.0):
    """Blink's measurement and analysis of a LINEAR mono frame, for callers
    outside Blink (the Stacking Suite's measuring workers).

    ``lin`` is the frame at about 1:2 of native resolution with full scale at
    1.0; ``scale`` is native pixels per pixel of ``lin``. The steps are
    BlinkTab._load_one_image's (SEP background on the linear frame, black
    floor, no-black-clip stretch to median 0.25, 16-bit storage) and then
    MetricsPanel._compute_one's (measure_and_analyze), so the numbers mean
    what Blink's do and blink_frame_rules' thresholds hold.

    Returns ``{"sky", "fwhm", "ecc", "stars", "noise", "patch", "trail",
    "an"}`` in plain floats and lists (it goes into a JSON cache), FWHM in
    native pixels, or None."""
    import sep
    from setiastro.saspro.imageops.stretch import stretch_mono_image
    try:
        data = np.ascontiguousarray(lin, dtype=np.float32)
        if data.ndim != 2 or data.size == 0:
            return None
        if not np.isfinite(data).all():
            data = np.nan_to_num(data, nan=0.0, posinf=1.0, neginf=0.0).astype(
                np.float32, copy=False)
        sky = float(sep.Background(data).globalback)
        if sky_saturated(sky):
            return {"sky": sky, "fwhm": 30.0, "ecc": 1.0, "stars": 0, "noise": float("nan"),
                    "patch": float("nan"), "trail": float("nan"), "an": None}
        st = stretch_mono_image(black_floor(data), 0.25, no_black_clip=True)
        ds = (np.clip(st, 0.0, 1.0) * 65535.0).astype(np.uint16).astype(np.float32) / 65535.0
        res = measure_and_analyze(ds)
    except Exception:
        return None
    if res is None:
        return {"sky": sky, "fwhm": 30.0, "ecc": 1.0, "stars": 0, "noise": float("nan"),
                "patch": float("nan"), "trail": float("nan"), "an": None}
    fwhm_ds, ecc, n, noise, patch, trail = res[:6]
    an = res[7] if len(res) > 7 else None
    if not np.isfinite(fwhm_ds):
        # Blink's "could not measure" values (MetricsPanel._compute_one)
        return _plain({"sky": sky, "fwhm": 30.0, "ecc": 1.0, "stars": n, "noise": noise,
                       "patch": patch, "trail": trail, "an": None})
    if isinstance(an, dict):
        an = dict(an, scale=float(scale))
    return _plain({"sky": sky, "fwhm": float(fwhm_ds) * float(scale), "ecc": ecc,
                   "stars": n, "noise": noise, "patch": patch, "trail": trail, "an": an})


def measure_and_analyze(ds: np.ndarray):
    """measure_ds, then blink_frame_analysis.analyze_frame on the same frame
    (tracking, doubled stars, satellite trails), in one trip to the worker.
    The analysis dict is appended as an 8th field (None if it failed); a
    frame measure_ds cannot measure still returns None."""
    res = measure_ds(ds)
    if res is None:
        return None
    try:
        from setiastro.saspro.blink_frame_analysis import analyze_frame
        an = analyze_frame(np.nan_to_num(np.asarray(ds, dtype=np.float32),
                                         nan=0.0, posinf=1.0, neginf=0.0))
    except Exception:
        an = None
    return tuple(res) + (an,)
