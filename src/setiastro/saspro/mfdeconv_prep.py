# src/setiastro/saspro/mfdeconv_prep.py
"""
Shared MFDeconv setup for all three engines (Normal, cuDNN, High-Octane).

MFDeconv's setup predates SASpro's GPU stacking path and did everything per
frame on the CPU:

  * the median seed was a single-threaded np.median over the whole frame cube
    (Sport) or ~700 small 256x256 tiles per frame (Normal / cuDNN);
  * every frame got its own SEP background + star extraction three to six
    times over: an FWHM estimate, a PSF detection waterfall retried across a
    sigma x kernel-size ladder, a star-mask threshold ladder and a variance
    map. On a 429-frame OSC set that never finished (12 h for 239 frames):
    every PSF fell back to a Gaussian after burning the whole retry ladder.

The frames are registered, so their stars sit in the same place. This module
builds the seed on the GPU (torch_rejection's reducers, which also run on
DirectML), detects stars ONCE on that low-noise seed, and leaves each frame
only a cut of its own pixels at those positions (psf_utils.psf_from_positions).

SASpro / Franklin Marek | www.setiastro.com
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

__all__ = ["median_seed", "seed_star_catalog", "frame_psfs", "highlight_weight", "RegionStop"]


def _band_rows(n, C, H, W, torch, dev, budget_bytes=None):
    row_bytes = max(1, n * C * W * 4)
    if budget_bytes is None:
        budget_bytes = 512 << 20
        try:
            if dev is not None and dev.type == "cuda":
                free_b, _ = torch.cuda.mem_get_info(dev)
                budget_bytes = int(free_b * 0.45)
            elif dev is not None and dev.type == "mps":
                budget_bytes = 1 << 30
        except Exception:
            pass
    # the frame-last copy, the no-data mask and the sort/topk work need ~2.5x the band
    rows = int(budget_bytes // int(row_bytes * 2.5))
    return int(max(1, min(H, rows)))


def _lower_nanmedian_np(band):
    """Lower median over axis 0 ignoring NaN (torch.nanmedian's convention), NaN where none."""
    s = np.sort(band, axis=0)                     # NaN sorts last
    cnt = np.count_nonzero(~np.isnan(band), axis=0)
    idx = np.clip((cnt - 1) // 2, 0, None)
    med = np.take_along_axis(s, idx[None], axis=0)[0]
    med[cnt == 0] = np.nan
    return med


def median_seed(get_band, n, C, H, W, *, torch=None, device=None,
                status_cb=lambda s: None, progress_cb=None, budget_bytes=None, io_workers=8):
    """Per-pixel LOWER median over frames, ignoring 0.0 (no-data) and non-finite samples.

    get_band(i, y0, y1) -> frame i rows y0:y1 as (C, y1-y0, W) float32 (a view is fine).
    Runs row bands on `device` through torch_rejection._nanmedian (DirectML-safe), or in
    NumPy with the same convention, so the seed is the same on every device. A pixel with
    no valid sample anywhere is 0.0 (no-data). Also returns each frame's per-channel
    maximum, (n, C), for the PSF clipped-core test, at no extra read cost.
    """
    seed = np.zeros((C, H, W), dtype=np.float32)
    fmax = np.full((n, C), -np.inf, dtype=np.float32)
    use_gpu = torch is not None and device is not None and getattr(device, "type", "cpu") != "cpu"
    rows = _band_rows(n, C, H, W, torch, device, budget_bytes) if use_gpu else \
        _band_rows(n, C, H, W, None, None, budget_bytes or (256 << 20))
    bands = [(y0, min(H, y0 + rows)) for y0 in range(0, H, rows)]
    pool = ThreadPoolExecutor(max_workers=max(1, min(int(io_workers), n)))     # frame reads
    ahead = ThreadPoolExecutor(max_workers=1)                                   # next-band prefetch

    def fill(y0, y1):
        buf = np.empty((n, C, y1 - y0, W), dtype=np.float32)

        def one(i):
            buf[i] = get_band(i, y0, y1)
        list(pool.map(one, range(n)))
        return buf

    status_cb(f"MFDeconv: median seed on {'the GPU (' + str(device) + ')' if use_gpu else 'the CPU'}, "
              f"{len(bands)} band(s) of {rows} rows, {n} frames")
    try:
        if use_gpu:
            from setiastro.saspro.torch_rejection import _nanmedian, _nan_to_num
            nxt = ahead.submit(fill, *bands[0])
            for bi, (y0, y1) in enumerate(bands):
                buf = nxt.result()
                if bi + 1 < len(bands):
                    nxt = ahead.submit(fill, *bands[bi + 1])   # read the next band while this one reduces
                with torch.no_grad():
                    t = torch.from_numpy(buf).to(device)
                    bad = (t == 0) | ~torch.isfinite(t)
                    fmax = np.maximum(fmax, t.masked_fill(bad, float("-inf")).amax(dim=(2, 3)).cpu().numpy())
                    t = t.masked_fill(bad, float("nan"))
                    del bad
                    med = _nan_to_num(torch, _nanmedian(torch, t, dim=0), nan=0.0)
                    seed[:, y0:y1] = med.float().cpu().numpy()
                    del t, med
                if progress_cb:
                    progress_cb((bi + 1) / len(bands))
            try:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            except Exception:
                pass
        else:
            def reduce_band(span):
                y0, y1 = span
                buf = fill(y0, y1)
                bad = (buf == 0) | ~np.isfinite(buf)
                with np.errstate(invalid="ignore"):
                    fm = np.where(bad, -np.inf, buf).max(axis=(2, 3))
                buf[bad] = np.nan
                med = _lower_nanmedian_np(buf)
                seed[:, y0:y1] = np.nan_to_num(med, nan=0.0)
                return fm
            with ThreadPoolExecutor(max_workers=max(1, min(4, (os.cpu_count() or 4) // 4))) as red:
                for bi, fm in enumerate(red.map(reduce_band, bands)):
                    fmax = np.maximum(fmax, fm)
                    if progress_cb:
                        progress_cb((bi + 1) / len(bands))
    finally:
        ahead.shutdown(wait=True)
        pool.shutdown(wait=True)
    fmax[~np.isfinite(fmax)] = 0.0
    return seed, fmax


def seed_star_catalog(seed2d, *, max_stars=200, frame_rms=None, status_cb=lambda s: None):
    """PSF stars from the seed: bright, round, isolated, not near a clip level.

    GPU detector when one is available (gpu_star_detect), SEP waterfall otherwise. Returns
    dict(x, y, fwhm) with x, y flux-descending (up to 4 x max_stars, so a frame can drop
    clipped or no-data stars and still have enough) and fwhm the median over the chosen
    stars, or None if the seed has no usable stars.
    """
    img = np.ascontiguousarray(seed2d, dtype=np.float32)
    H, W = img.shape
    x = y = flux = peak = fw = ba = None
    try:
        from setiastro.saspro import gpu_star_detect as G
        res = G.detect_stars_full(img, detection_sigma=10.0, max_stars=20000, min_separation=3)
        if res is not None and len(res["x"]) >= 5:
            x, y, flux, peak = res["x"], res["y"], res["flux"], res["peak"]
            fw, ba = res["fwhm"], 1.0 - res["ecc"]
            src = "GPU"
    except Exception:
        res = None
    if x is None:
        from setiastro.saspro.psf_utils import detect_stars_waterfall
        cat = detect_stars_waterfall(img, sigma_ladder=(100.0, 50.0, 25.0, 12.0, 6.0), target_count=2000)
        if cat is None or int(cat.get("n", 0)) < 1:
            status_cb("MFDeconv: no stars found on the seed image")
            return None
        x, y, flux = cat["x"], cat["y"], cat["flux"]
        a, b = np.asarray(cat["a"]), np.asarray(cat["b"])
        iy = np.clip(np.rint(np.asarray(y)).astype(np.int64), 0, H - 1)
        ix = np.clip(np.rint(np.asarray(x)).astype(np.int64), 0, W - 1)
        peak = img[iy, ix]                          # the waterfall catalogue has no peak column
        fw = 2.3548 * np.sqrt((a * a + b * b) / 2.0)
        ba = b / np.maximum(a, 1e-9)
        src = "SEP"
    x, y, flux, peak = (np.asarray(v, dtype=np.float64) for v in (x, y, flux, peak))
    fw, ba = np.asarray(fw, dtype=np.float64), np.asarray(ba, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(fw) & (fw > 0.5) & (flux > 0)
    fwm = float(np.median(fw[ok])) if ok.any() else 3.0
    r_edge = int(4 * fwm) + 8
    sel = (ok & (fw >= 0.6 * fwm) & (fw <= 1.8 * fwm)
           & (x > r_edge) & (x < W - r_edge) & (y > r_edge) & (y < H - r_edge)
           & (peak < 0.8 * float(np.nanmax(img))))
    # Roundness: b/a >= 0.8 while most bright stars pass it (a round field, unchanged);
    # relative to the field's own stars when every sub is smeared the same way (a fixed
    # 0.8 then kept only the odd round star).
    from setiastro.saspro.psf_utils import relative_roundness_floor
    ba_min = relative_roundness_floor(ba[sel], flux[sel], base=0.8)
    sel = sel & (ba >= ba_min)
    # isolation: no other source within ~4 FWHM brighter than 5 % of this one
    idx = np.flatnonzero(sel)
    if idx.size and x.size > 1:
        try:
            from scipy.spatial import cKDTree
            tree = cKDTree(np.column_stack([x, y]))
            keep = []
            for i in idx:
                nb = tree.query_ball_point([x[i], y[i]], r=4.0 * fwm)
                if all(j == i or flux[j] < 0.05 * flux[i] for j in nb):
                    keep.append(i)
            idx = np.asarray(keep, dtype=np.int64)
        except Exception:
            pass
    if idx.size == 0:
        status_cb("MFDeconv: no isolated PSF stars on the seed image")
        return None
    idx = idx[np.argsort(-flux[idx])][: 4 * int(max_stars)]
    fwhm = float(np.median(fw[idx]))
    status_cb(f"MFDeconv: PSF stars from the seed ({src}): {idx.size} of {x.size} detections, FWHM≈{fwhm:.2f}px, "
              f"b/a≥{ba_min:.2f}")
    return {"x": x[idx], "y": y[idx], "fwhm": fwhm,
            "all_x": x, "all_y": y, "all_flux": flux}     # every detection, for isolation tests


def cell_sky_rms(sub, cell=16):
    """Sky level and noise of one (strided) plane, SEP-Background style, in NumPy.

    Per cell: median and IQR/1.349 of the valid samples (0.0 / non-finite = no-data),
    one sort, no Python loop; a 3x3 median filter over the cell grid; bilinear back to
    the plane's shape. Returns (rms_map, global_rms, global_sky). sep.Background holds
    the GIL, so frames could not run in parallel (8 threads: 0.68 s vs 0.75 s serial).
    """
    import cv2
    a = np.asarray(sub, dtype=np.float32)
    h, w = a.shape
    ny, nx = max(1, h // cell), max(1, w // cell)
    c = a[:ny * cell, :nx * cell].reshape(ny, cell, nx, cell).transpose(0, 2, 1, 3).reshape(ny, nx, cell * cell)
    bad = ~np.isfinite(c) | (c == 0.0)
    s = np.sort(np.where(bad, np.inf, c), axis=2)          # no-data sorts last
    cnt = (~bad).sum(axis=2)
    ok = cnt >= max(8, (cell * cell) // 4)

    def q(f):
        i = np.clip(np.floor((cnt - 1) * f).astype(np.int64), 0, None)
        return np.take_along_axis(s, i[..., None], axis=2)[..., 0]
    with np.errstate(invalid="ignore"):          # empty cells (inf - inf) are replaced below
        med = q(0.5)
        rms = (q(0.75) - q(0.25)) / 1.349
    if not ok.any():
        g = a[np.isfinite(a) & (a != 0.0)]
        r = float(np.std(g)) if g.size else 1e-3
        return np.full((h, w), r, np.float32), r, float(np.median(g)) if g.size else 0.0
    gsky, grms = float(np.median(med[ok])), float(np.median(rms[ok]))
    med = np.where(ok, med, gsky).astype(np.float32)
    rms = np.where(ok, rms, grms).astype(np.float32)
    if ny >= 3 and nx >= 3:
        from scipy.ndimage import median_filter
        rms = median_filter(rms, size=3, mode="nearest")
    rms_map = cv2.resize(rms, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.maximum(rms_map, 1e-6).astype(np.float32), max(grms, 1e-6), gsky


def seed_halo_profile(seed2d, cat, *, r_max=60, max_stars=200, ee_keep=0.998, status_cb=lambda s: None):
    """The PSF's extended halo, measured once on the (high-SNR) median seed.

    Per star: azimuthal median in 1 px rings out to r_max, sky from a ring beyond it
    (r_max+8 .. r_max+20), divided by the flux inside r_max; median over bright stars
    with no neighbour above 2 % of their flux within r_max. Made monotone (a PSF's halo
    only falls) and cut where it holds all but (1 - ee_keep) of the light.

    On IC 410 Ha (9 px FWHM) 17 % of a star's light lies outside r = 9 px, 3 % outside
    20 px; ~all within 40. A kernel that stops short leaves that light in the image as
    a halo shelf, and the solver digs a dark dip inside it to explain the shelf's own
    spill: the "ring around every star". Returns dict(prof, R) or None.
    """
    img = np.asarray(seed2d, dtype=np.float32)
    H, W = img.shape
    ax, ay, af = (np.asarray(cat[k], dtype=np.float64) for k in ("all_x", "all_y", "all_flux"))
    RB = int(r_max) + 20
    cand = np.flatnonzero((ax > RB) & (ax < W - RB - 1) & (ay > RB) & (ay < H - RB - 1) & (af > 0))
    if cand.size == 0:
        return None
    pk = np.array([img[int(round(ay[i])), int(round(ax[i]))] for i in cand])
    cand = cand[pk < 0.6 * float(np.nanmax(img))]                 # no clipped cores
    cand = cand[np.argsort(-af[cand])][: 4 * int(max_stars)]
    try:
        from scipy.spatial import cKDTree
        tree = cKDTree(np.column_stack([ax, ay]))
        iso = [i for i in cand if all(j == i or af[j] < 0.02 * af[i]
                                      for j in tree.query_ball_point([ax[i], ay[i]], r=float(r_max)))]
    except Exception:
        iso = list(cand)
    iso = iso[: int(max_stars)]
    if len(iso) < 5:
        status_cb(f"MFDeconv: halo profile skipped ({len(iso)} isolated bright stars)")
        return None
    yy, xx = np.mgrid[-RB:RB + 1, -RB:RB + 1]
    rr = np.hypot(yy, xx)
    ri = np.rint(rr).astype(np.int64).ravel()
    sky = ((rr >= r_max + 8) & (rr < RB)).ravel()
    inside = (rr <= r_max).ravel()
    rings = [np.flatnonzero(ri == r) for r in range(int(r_max) + 1)]
    npix = np.array([len(g) for g in rings], dtype=np.float64)
    profs = []
    for i in iso:
        X, Y = int(round(ax[i])), int(round(ay[i]))
        box = img[Y - RB:Y + RB + 1, X - RB:X + RB + 1].astype(np.float64).ravel()
        if not np.all(np.isfinite(box)) or np.any(box[inside] == 0.0):
            continue
        box = box - np.median(box[sky])
        tot = box[inside].sum()
        if tot <= 0:
            continue
        profs.append(np.array([np.median(box[g]) for g in rings]) / tot)
    if len(profs) < 5:
        return None
    P_all = np.array(profs)
    p = np.median(P_all, axis=0)
    # Far out only the brightest stars carry signal: past 20 px take the median of the
    # brightest 30 (iso is flux-ordered), else the far halo drowns in faint stars' noise
    # and the kernel stops short, stranding a faint shoulder around bright stars.
    nb = min(30, len(profs))
    if nb >= 5 and len(p) > 21:
        p[21:] = np.median(P_all[:nb, 21:], axis=0)
    p = np.minimum.accumulate(np.clip(p, 0.0, None))           # a halo only falls
    # Power-law tail past where the measured halo ends (wide-angle PSF halos fall as
    # ~ r^-2.5 .. r^-3): fit log p on [r_fit0, r_end] and extend to r_ext.
    pos = np.flatnonzero(p > 0)
    r_end = int(pos[-1]) if pos.size else 0
    r_fit0 = max(10, r_end // 2)
    if r_end - r_fit0 >= 6:
        rf = np.arange(r_fit0, r_end + 1, dtype=np.float64)
        slope, icpt = np.polyfit(np.log(rf), np.log(p[r_fit0:r_end + 1]), 1)
        if -6.0 < slope < -1.5:
            r_ext = int(max(r_max, min(3 * r_end, 120)))
            tail = np.exp(icpt) * np.arange(r_end + 1, r_ext + 1, dtype=np.float64) ** slope
            p = np.concatenate([p[:r_end + 1], tail])
            nr = np.arange(len(p), dtype=np.float64)
            npix = np.maximum(np.pi * ((nr + 0.5) ** 2 - np.maximum(nr - 0.5, 0.0) ** 2), 1.0)
            npix[0] = 1.0
    ee = np.cumsum(p * npix)
    if ee[-1] <= 0:
        return None
    R = int(np.searchsorted(ee / ee[-1], float(ee_keep)))
    R = int(min(max(R, 8), len(p) - 1))
    status_cb(f"MFDeconv: seed halo from {len(profs)} stars: {100 * (1 - ee[min(9, R)] / ee[-1]):.0f}% of a star's "
              f"light beyond r=9px, {100 * (1 - ee[min(20, R)] / ee[-1]):.1f}% beyond 20px → kernel radius {R}px")
    return {"prof": p[:R + 1].astype(np.float64), "R": R}


def frame_halo_profile(image, xs, ys, r_t, sky_radii, *, planes=None, max_stars=80):
    """One frame's own radial halo profile out to r_t (azimuthal medians per star, sky from
    a ring beyond the halo, normalised by the flux inside r_t, median over stars). Frames
    differ by ~2x at r ~ 1.2 FWHM (seeing), so the seed's halo is too heavy for good
    frames and too light for bad ones. Returns (prof,) per plane as a list, or None."""
    srcs = [np.asarray(image)] if planes is None else [np.asarray(p) for p in planes]
    H, W = srcs[0].shape[-2:]
    RB = int(sky_radii[1])
    yy, xx = np.mgrid[-RB:RB + 1, -RB:RB + 1]
    rr = np.hypot(yy, xx)
    ri = np.rint(rr).astype(np.int64).ravel()
    sky = ((rr >= float(sky_radii[0])) & (rr < RB)).ravel()
    inside = (rr <= r_t).ravel()
    rings = [np.flatnonzero(ri == r) for r in range(int(r_t) + 1)]
    out = [[] for _ in srcs]
    for x, y in zip(xs, ys):
        if len(out[0]) >= int(max_stars):
            break
        X, Y = int(round(float(x))), int(round(float(y)))
        if Y - RB < 0 or X - RB < 0 or Y + RB + 1 > H or X + RB + 1 > W:
            continue
        rows, ok = [], True
        for p in srcs:
            b = np.asarray(p[Y - RB:Y + RB + 1, X - RB:X + RB + 1], dtype=np.float64).ravel()
            if not np.all(np.isfinite(b)) or np.any(b[inside] == 0.0):
                ok = False; break
            b = b - np.median(b[sky])
            t = b[inside].sum()
            if t <= 0:
                ok = False; break
            rows.append(np.array([np.median(b[g]) for g in rings]) / t)
        if ok:
            for o, r_ in zip(out, rows):
                o.append(r_)
    if len(out[0]) < 5:
        return None
    return [np.minimum.accumulate(np.clip(np.median(np.array(o), 0), 0.0, None)) for o in out]


def assemble_halo_kernel(core, halo, r_b, blend=3.0, frame_prof=None, r_t=None, fraction=1.0,
                         fraction_far=None, r_far=None):
    """Frame core + seed halo: the frame's own measured kernel inside r_b, the seed halo
    (scaled to meet the core's ring at r_b) outside, cross-faded over `blend` px; one
    (2R+1)^2 kernel, sum 1. `core` (k,k) or (C,k,k) with k//2 >= r_b + blend/2."""
    core = np.asarray(core, dtype=np.float64)
    if core.ndim == 3:
        return np.stack([assemble_halo_kernel(core[c], halo, r_b, blend,
                                              None if frame_prof is None else frame_prof[c], r_t, fraction,
                                              fraction_far, r_far)
                         for c in range(core.shape[0])], 0)
    prof, R = np.asarray(halo["prof"], dtype=np.float64), int(halo["R"])
    if frame_prof is not None and r_t is not None:
        # this frame's own halo out to r_t, the seed's shape only beyond, met at r_t
        fp = np.asarray(frame_prof, dtype=np.float64)
        rt = int(min(r_t, len(fp) - 1, R))
        tail = prof[rt:] * (fp[rt] / prof[rt] if prof[rt] > 0 else 0.0)
        prof = np.concatenate([fp[:rt], tail]) if _HALO_SEED_TAIL else np.concatenate([fp[:rt + 1], np.zeros(R - rt)])
    if fraction != 1.0:
        # Deconvolve only part of the halo. With the whole (correctly measured) halo the
        # unregularised solve over-subtracts around stars on a bright background, a dark
        # ring that deepens with iterations; half the halo beyond the join measured clean
        # on IC 410 at kappa 1.05 and 2 (no shelf, no ring), more nebula detail than none.
        rb = int(r_b)
        f = np.full(len(prof), float(fraction))
        if fraction_far is not None and r_far is not None:
            # the faint outer halo deconvolved in full: left at `fraction` it stays as a flat
            # plateau around bright stars, and the collapsed inner halo against it reads as
            # a dark ring (Frank's v4: 0.6 sigma at 21-24 px, 0.7 at 28-36 on dark sky)
            r0, r1 = float(r_far[0]), float(r_far[1])
            rr_ = np.arange(len(prof), dtype=np.float64)
            f = f + (float(fraction_far) - f) * np.clip((rr_ - r0) / max(r1 - r0, 1e-6), 0.0, 1.0)
        prof = np.concatenate([prof[:rb + 1], prof[rb + 1:] * f[rb + 1:]])
    k = core.shape[0]
    h = k // 2
    K = 2 * R + 1
    big = np.zeros((K, K), dtype=np.float64)
    if h <= R:
        big[R - h:R + h + 1, R - h:R + h + 1] = core
    else:
        big = core[h - R:h + R + 1, h - R:h + R + 1].copy()
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    rr = np.hypot(yy, xx)
    ri = np.minimum(np.rint(rr).astype(np.int64), R)
    cy = np.mgrid[-h:h + 1, -h:h + 1]
    cr = np.rint(np.hypot(cy[0], cy[1])).astype(np.int64)
    m_core = float(core[cr == int(r_b)].mean())
    s = m_core / prof[int(r_b)] if prof[int(r_b)] > 0 else 1.0
    halo_img = np.where(rr <= R + 0.5, s * prof[ri], 0.0)
    w = np.clip((rr - (r_b - blend / 2.0)) / blend, 0.0, 1.0)
    out = np.clip((1.0 - w) * big + w * halo_img, 0.0, None)
    return (out / max(out.sum(), 1e-12)).astype(np.float32)


_HALO_SEED_TAIL = True        # beyond the per-frame range, continue with the seed halo's shape


def halfmax_fwhm(psf):
    """FWHM from where the kernel's azimuthal profile falls to half its peak. Second
    moments grow with the kernel size (wings, noise), so they can't size a kernel."""
    p = np.clip(np.asarray(psf, dtype=np.float64), 0.0, None)
    k = p.shape[0]
    c = (k - 1) / 2.0
    yy, xx = np.mgrid[0:k, 0:k]
    rr = np.hypot(yy - c, xx - c)
    # 1 px rings centred on integer radii: never empty on a pixel grid (a half-pixel
    # ring [0.5, 1) holds no pixel at all)
    ring = np.rint(rr).astype(np.int64)
    nr = int(c) + 1
    cnt = np.bincount(ring.ravel(), minlength=nr)[:nr]
    prof = np.bincount(ring.ravel(), weights=p.ravel(), minlength=nr)[:nr] / np.maximum(cnt, 1)
    peak = float(prof[0])
    if peak <= 0:
        return float("nan")
    below = np.flatnonzero(prof < 0.5 * peak)
    if below.size == 0:
        return float("nan")
    j = int(below[0])
    v0, v1 = prof[j - 1], prof[j]
    r = (j - 1) + (v0 - 0.5 * peak) / max(v0 - v1, 1e-12)
    return float(2.0 * r)


def seed_psf_fwhm(seed2d, cat, ksize_big):
    """Half-max FWHM of the seed's own PSF, cut at the catalogue stars in a generous kernel."""
    from setiastro.saspro.psf_utils import psf_from_positions
    psf, used = psf_from_positions(seed2d, cat["x"], cat["y"], ksize_big, fwhm_px=cat["fwhm"], max_stars=80)
    if psf is None:
        return float(cat["fwhm"])
    f = halfmax_fwhm(psf)
    return float(f) if np.isfinite(f) and f > 0.5 else float(cat["fwhm"])


def frame_psfs(n, get_frame, cat, ksize, *, per_channel=False, clip_levels=None, max_stars=80, cut_kw=None,
               fallback=None, status_cb=lambda s: None, workers=8):
    """One PSF per frame from the seed catalogue (no detection). get_frame(i) -> 2-D (luma)
    or (C,H,W); with per_channel and C == 3 each channel gets its own PSF from the same stars.
    fallback(i) supplies a kernel for a frame with no usable star. Returns (psfs, used_counts)."""
    from setiastro.saspro.psf_utils import psf_from_positions

    def one(i):
        a = get_frame(i)
        planes = None
        if a.ndim == 3:
            if per_channel and a.shape[0] == 3:
                planes = [a[c] for c in range(3)]
                img = a[0]
            else:
                img = a[0]
        else:
            img = a
        cl = None if clip_levels is None else list(clip_levels[i])
        if cl is not None and planes is None:
            cl = cl[:1]
        psf, used = psf_from_positions(img, cat["x"], cat["y"], ksize, planes=planes, fwhm_px=cat["fwhm"],
                                       max_stars=max_stars, clip_levels=cl, **(cut_kw or {}))
        if psf is None and fallback is not None:
            psf = fallback(i)
        return psf, used

    with ThreadPoolExecutor(max_workers=max(1, min(int(workers), n))) as ex:
        out = list(ex.map(one, range(n)))
    psfs = [p for p, _ in out]
    used = [u for _, u in out]
    status_cb(f"MFDeconv: per-frame PSFs from {int(np.median(used)) if used else 0} stars (median), "
              f"{sum(1 for u in used if u == 0)} frame(s) on the fallback")
    return psfs, used


# --------------------------------------------------------------------------------------
# Where to stop: stars, shadows, highlights
# --------------------------------------------------------------------------------------

def highlight_weight(seed, snr_split=10.0, smooth_px=4.0, feather_px=8.0):
    """0..1 'highlight' weight per pixel (per channel for a (C,H,W) seed): the nebula whose
    signal-to-noise is high enough to deconvolve further. 0 = shadow, 1 = highlight.

    SNR = the Gaussian-smoothed signal above the dark-sky level (1st percentile of the
    smoothed plane) over the plane's own per-pixel noise (neighbour differences, which
    nebula structure barely moves). The weight rises smoothly from SNR = split/2 to
    2 x split on a log scale and is then feathered, so a region that has stopped fades
    into one that is still running without a seam. On IC 410 Ha (83 x 900 s) the median
    pixel sits at SNR ~12 and a split at ~12 follows the dark lanes.
    """
    import cv2
    a = np.asarray(seed, dtype=np.float32)
    planes = a if a.ndim == 3 else a[None]
    out = np.empty(planes.shape, dtype=np.float32)
    lo, hi = np.log10(max(snr_split, 1e-6) / 2.0), np.log10(max(snr_split, 1e-6) * 2.0)
    for c in range(planes.shape[0]):
        p = np.ascontiguousarray(planes[c])
        W = p.shape[1]
        dx = (p[::2, 1::2][:, :W // 2 - 1] - p[::2, 0::2][:, :W // 2 - 1]).ravel()
        dx = dx[np.isfinite(dx) & (dx != 0.0)]
        noise = 1.4826 * float(np.median(np.abs(dx - np.median(dx)))) / np.sqrt(2.0) if dx.size else 0.0
        sm = cv2.GaussianBlur(np.nan_to_num(p), (0, 0), float(smooth_px), borderType=cv2.BORDER_REFLECT)
        valid = np.isfinite(p) & (p != 0.0)
        if not np.isfinite(noise) or noise <= 0 or not valid.any():
            out[c] = 1.0                       # no noise estimate: treat it all as highlight
            continue
        sky = float(np.percentile(sm[valid][::7], 1.0))
        snr = (sm - sky) * (1.0 / noise)
        del sm
        np.maximum(snr, 1e-3, out=snr)
        np.log10(snr, out=snr)
        t = np.clip((snr - lo) / (hi - lo), 0.0, 1.0)
        del snr
        w = t * t * (3.0 - 2.0 * t)
        out[c] = cv2.GaussianBlur(w, (0, 0), float(feather_px), borderType=cv2.BORDER_REFLECT)
    return out[0] if a.ndim == 2 else out


class RegionStop:
    """Where each part of the image stops (Frank, 2026-12-02).

    MFD is for the nebula. Stars deconvolved for the whole run came out as hard dots and
    were where the rings came from, so the star footprints get `star_iters` iterations
    and then keep that state. The nebula runs on in two parts split by signal-to-noise:
    the shadows stop at a looser tolerance (more iterations there only add mottle), the
    high-SNR highlights at a tighter one. The run ends when all three have stopped.

    fp: star footprint, 0 (nebula) .. 1 (star), (H,W), or None (no stars region).
    hl: highlight weight of the nebula, 0 (shadow) .. 1 (highlight), (H,W) or (C,H,W),
        or None (all of the nebula is highlight).
    Both are soft, so a stopped region fades into a running one. NumPy or torch: the
    maps, du and eff only need to be of the same kind.
    up: brings a map plane to the image's grid, for a solver that keeps the maps on the
        frames' own grid and works one channel at a time (mfdeconv_gpu: freeze_plane,
        add_crits). The whole-image calls (freeze_map, step with du) take the maps as
        they are.
    """
    NAMES = ("stars", "shadows", "highlights")

    def __init__(self, fp, hl, *, star_iters, shadow_tol, highlight_tol, min_iters, up=None):
        self.fp, self.hl = fp, hl
        self._up = (lambda m: m) if up is None else up
        self.star_iters = max(0, int(star_iters))
        self.tol = {"shadows": float(shadow_tol), "highlights": float(highlight_tol)}
        self.min_iters = int(min_iters)
        m_fp = 0.0 if fp is None else float(fp.mean())
        if hl is None:
            m_hl = 1.0 - m_fp
        else:
            m_hl = float(hl.mean()) if fp is None else float((hl * (1.0 - fp)).mean())
        self.frac = {"stars": m_fp, "highlights": m_hl, "shadows": max(0.0, 1.0 - m_fp - m_hl)}
        # a region with (almost) no pixels is done from the start
        self.frozen = {k: self.frac[k] < 1e-4 for k in self.NAMES}
        if self.star_iters == 0:
            self.frozen["stars"] = True
        self._f_key, self._f = None, None
        self.changed = False          # True on the first freeze_map() after a region stopped

    def describe(self):
        def part(k, how):
            return f"{k} {100 * self.frac[k]:.0f}% ({how})"
        return ("MFDeconv: stop regions: "
                + part("stars", f"{self.star_iters} iteration(s)") + ", "
                + part("shadows", f"stop {self.tol['shadows']:.0e}") + ", "
                + part("highlights", f"stop {self.tol['highlights']:.0e}"))

    def _w(self, name, c=None):
        """One region's weight map; for channel `c` only when given."""
        neb = 1.0 if self.fp is None else (1.0 - self.fp)
        if name == "stars":
            return 0.0 if self.fp is None else self.fp
        h = 1.0 if self.hl is None else (self.hl if c is None else self._channel(self.hl, c))
        return neb * h if name == "highlights" else neb * (1.0 - h)

    def freeze_map(self):
        """0 where a region still runs .. 1 where it has stopped; None while nothing has."""
        key = tuple(self.frozen[k] for k in self.NAMES)
        self.changed = key != self._f_key
        if key != self._f_key:
            f = 0.0
            for k in self.NAMES:
                if self.frozen[k]:
                    f = f + self._w(k)
            self._f = None if isinstance(f, float) else f
            self._f_key = key
        return self._f

    @staticmethod
    def _channel(m, c):
        return m if m.ndim == 2 else m[c if m.shape[0] > 1 else 0]

    def freeze_plane(self, c):
        """Channel `c` of the last freeze_map(), on the image's grid."""
        return self._up(self._channel(self._f, c))

    def add_crits(self, sums, du, eff, c):
        """Add one channel (planes du, eff) to `sums`; mean_crits() gives what crits() gives."""
        e = eff.to(du.dtype)
        for k in ("shadows", "highlights"):
            if self.frozen[k]:
                continue
            w = self._w(k, c)
            w = e * (w if isinstance(w, float) else self._up(w))
            a, s = sums.get(k, (0.0, 0.0))
            sums[k] = (a + float((du * w).sum()), s + float(w.sum()))
            del w

    @staticmethod
    def mean_crits(sums):
        return {k: (a / s if s > 0 else 0.0) for k, (a, s) in sums.items()}

    def crits(self, du, eff):
        """Mean |u_k/u_k-1 - 1| over each running nebula region (soft weights)."""
        e = eff.astype(du.dtype) if isinstance(eff, np.ndarray) else eff.to(du.dtype)
        out = {}
        for k in ("shadows", "highlights"):
            if self.frozen[k]:
                continue
            w = self._w(k) * e
            s = float(w.sum())
            out[k] = float((du * w).sum()) / s if s > 0 else 0.0
            del w
        return out

    def step(self, it, du=None, eff=None, crits=None):
        """After iteration `it`: stop what is done. Returns (crits, messages, all_stopped).
        The crits come from du and eff, or ready-made."""
        c = self.crits(du, eff) if du is not None else (crits or {})
        msgs = []
        if not self.frozen["stars"] and it >= self.star_iters:
            self.frozen["stars"] = True
            msgs.append(f"stars done after {it} iteration(s); they keep this state")
        if it >= self.min_iters:
            for k, v in c.items():
                if v < self.tol[k]:
                    self.frozen[k] = True
                    msgs.append(f"{k} done")
        return c, msgs, all(self.frozen.values())

    def line(self, it, max_iters, c):
        parts = []
        for k in ("shadows", "highlights"):
            if self.frac[k] < 1e-4:
                continue
            parts.append(f"{k} {c[k]:.2e} (stop {self.tol[k]:.0e})" if k in c else f"{k} done")
        return f"MFDeconv iter {it}/{max_iters}: " + " | ".join(parts)
