# saspro/psf_utils.py
from __future__ import annotations
import numpy as np
import sep
sep.set_extract_pixstack(20000000)

from typing import Optional, Tuple

EPS = 1e-6


def relative_roundness_floor(ba, flux, base: float, k: float = 3.0, n_bright: int = 500) -> float:
    """Lowest b/a a PSF star may have.

    `base` is the cut for a round PSF, and it stays exactly that while the bright stars'
    median b/a is at or above it (a round field is untouched). When every sub of a stack
    is smeared the same way (RA drift, wind, tilt) the PSF itself is elongated, the
    median falls below `base`, and a fixed cut keeps only the odd star that happens to
    read round. On 4 real Bubble Ha subs given one common smear (SEP shapes), the seed's
    PSF stars fell 253 -> 43 -> 10 -> 1 at b/a >= 0.8, and the seed FWHM that sizes every
    kernel went 7.9 -> 6.1 -> 12.7 px. Below the median the cut sits as far under it as
    `base` sat over it, and at most k robust sigmas under it, so in an elongated field
    only the shape outliers (blends, galaxies) go. Continuous in the median.
    """
    base = float(base)
    ba = np.asarray(ba, dtype=np.float64).ravel()
    flux = np.asarray(flux, dtype=np.float64).ravel()
    ok = np.isfinite(ba) & np.isfinite(flux) & (ba > 0)
    if int(ok.sum()) < 10:
        return base
    idx = np.flatnonzero(ok)
    idx = idx[np.argsort(-flux[idx])][: int(n_bright)]
    v = ba[idx]
    med = float(np.median(v))
    if med >= base:
        return base
    sig = 1.4826 * float(np.median(np.abs(v - med)))
    return float(min(base, max(med - float(k) * sig, 2.0 * med - base)))


# =============================================================================
#  Shared descending-threshold star detection
#
#  Rich star fields at low sigma balloon sep.extract time (Frank's example:
#  53,105 sources at sigma=15 on one image), and most of those extra
#  detections are noise-level shape measurements that then pollute any
#  downstream median PSF / FWHM statistics. The waterfall runs sep.Background
#  ONCE (the expensive fixed cost) and re-extracts with progressively lower
#  sigma thresholds until we have enough well-formed stars for a stable
#  statistic, or we hit the user-specified floor.
#
#  This lives in psf_utils.py so both the PSF viewer and other star-based
#  analyses can share it. image_peeker_pro.py has an equivalent private copy
#  that should be refactored to import from here.
# =============================================================================
def detect_stars_waterfall(gray: np.ndarray,
                           sigma_ladder: Tuple[float, ...] = (100.0, 50.0, 25.0, 12.0, 6.0, 3.0),
                           target_count: int = 1000,
                           min_area: int = 5,
                           quality_filter: bool = True,
                           strips: bool = False) -> Optional[dict]:
    """
    Descending-threshold star detection. Runs sep.Background once and
    re-extracts at each rung of `sigma_ladder` until the (optionally
    quality-filtered) catalogue has >= target_count entries, then stops.

    quality_filter (default True) drops SEP detections with:
      - flag != 0                   (saturation, blending, truncation)
      - npix < min_area             (single-pixel spikes, cosmic rays)
      - malformed ellipse (a > 0, b > 0, b <= a)
    Set False to preserve pre-filter counts (matches older callers that
    computed statistics over the raw extract).

    strips=True extracts a dense rung over horizontal strips
    (sep_tiled.extract_strips): the same catalogue, but sep.extract holds the
    GIL for the whole call -- one full-frame call on a rich 26 MP master is
    ~6 s at sigma 100 and ~3 min at sigma 15 with the GUI frozen -- and strips
    hold it ~0.5 s at a time (and are faster there). For callers on a QThread
    in the GUI process. Only dense star-field rungs are stripped (_strips_pay);
    elsewhere one call is faster and holds the GIL about as long.

    Returns None if even the last rung produced no usable stars, otherwise
    a dict of float64 arrays plus:
      n              : number of stars in the returned catalogue
      sigma_stopped  : the sigma level of the last extract we accepted
      total_at_stop  : raw sep.extract count at that sigma (pre-filter),
                       so callers can report "1024/17800 stars kept".
    """
    data = np.ascontiguousarray(gray, dtype=np.float32)
    try:
        bkg = sep.Background(data)
    except Exception:
        return None
    sub = data - bkg.back()
    try:
        rms = bkg.globalrms
    except Exception:
        rms = float(np.median(bkg.rms()))

    best: Optional[dict] = None
    for sig in sigma_ladder:
        try:
            if strips and _strips_pay(sub, float(sig) * float(rms), int(min_area)):
                from setiastro.saspro.sep_tiled import extract_strips
                stars = extract_strips(sep, sub, float(sig), err=rms, minarea=int(min_area))
            else:
                stars = sep.extract(sub, thresh=float(sig), err=rms, minarea=int(min_area))
        except Exception:
            # Pixstack overflow at very low sigma on a huge field lands here;
            # keep whatever we already had and stop descending.
            break
        if stars is None or len(stars) == 0:
            continue

        names = stars.dtype.names
        n_raw = int(len(stars))
        if quality_filter:
            flag = stars['flag'] if 'flag' in names else np.zeros(n_raw, dtype=int)
            npix = stars['npix'] if 'npix' in names else np.full(n_raw, min_area + 1, dtype=int)
            a = stars['a']; b = stars['b']
            good = (flag == 0) & (npix >= min_area) & (a > 0) & (b > 0) & (b <= a)
        else:
            good = np.ones(n_raw, dtype=bool)

        n_good = int(good.sum())
        if n_good == 0:
            continue

        best = {
            'x':     stars['x'][good].astype(np.float64, copy=False),
            'y':     stars['y'][good].astype(np.float64, copy=False),
            'a':     stars['a'][good].astype(np.float64, copy=False),
            'b':     stars['b'][good].astype(np.float64, copy=False),
            'theta': stars['theta'][good].astype(np.float64, copy=False),
            'flux':  (stars['flux'] if 'flux' in names
                      else np.zeros(n_good))[good].astype(np.float64, copy=False),
            'flag':  (stars['flag'] if 'flag' in names
                      else np.zeros(n_good, dtype=int))[good].astype(np.int32, copy=False),
            'npix':  (stars['npix'] if 'npix' in names
                      else np.zeros(n_good, dtype=int))[good].astype(np.int32, copy=False),
            'n':             n_good,
            'sigma_stopped': float(sig),
            'total_at_stop': n_raw,
        }
        if n_good >= target_count:
            break

    return best


# Strips keep each GIL hold short, but every strip call also sets up SEP's
# process-global pixel stack (20M in the GUI process, ~0.25 s a call), so they
# only pay on a dense star field, where one call's cost grows faster than its
# object count. On nebulosity they lose: an object taller than two strip
# margins makes every strip it crosses re-extract with wider margins, so the
# strips cost several times one call and their GIL holds grow toward one
# call's anyway. Connected components of the smoothed, thresholded image
# predict both (object count and tall objects), and cv2 counts them without
# holding the GIL. Measured on real masters, one call vs 256-row strips:
#   star fields  9.2k objects, 0 tall   6.4 s vs 5.4 s  (longest hold 0.44 s)
#                41.7k objects, 0 tall  ~3 min vs 33 s (4.2 s)
#                8.2k objects, 3 tall   13.1 s vs 5.9 s (0.64 s)
#                13.1k objects, 5 tall  45 s vs 25 s    (3.3 s)
#   nebulosity   5.8k objects, 11 tall  7.4 s vs 26 s   (4.2 s)  -> one call
#                2.9k objects           2.9 s vs 12.6 s          -> one call
_STRIP_MIN_OBJECTS = 4000
_STRIP_TALL_ROWS = 128          # 2 x sep_tiled.extract_strips' default margin
_SEP_SMOOTH = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32) / 16.0  # SEP's default filter


def _strips_pay(sub: np.ndarray, level: float, min_area: int) -> bool:
    """Is extracting at absolute `level` a dense star field, where strips beat one call?"""
    min_area = max(1, int(min_area))
    if int(np.count_nonzero(sub > level)) <= _STRIP_MIN_OBJECTS * min_area:
        return False                       # too few pixels for that many objects
    try:
        import cv2
        sm = cv2.filter2D(sub, -1, _SEP_SMOOTH, borderType=cv2.BORDER_REPLICATE)
        _, _, stats, _ = cv2.connectedComponentsWithStats((sm > level).astype(np.uint8), connectivity=8)
    except Exception:
        return False                       # one call, as without strips
    st = stats[1:]
    st = st[st[:, cv2.CC_STAT_AREA] >= min_area]
    n_obj = int(len(st))
    if n_obj <= _STRIP_MIN_OBJECTS:
        return False
    n_tall = int(np.count_nonzero(st[:, cv2.CC_STAT_HEIGHT] > _STRIP_TALL_ROWS))
    return n_tall * 1000 <= n_obj          # at most ~1 extended object per 1000


def median_star_stamp(gray: np.ndarray, xs, ys, half: int,
                      max_stars: int = 500) -> Optional[np.ndarray]:
    """
    Median of real-image cutouts around detected stars: what an actual star
    in this image looks like at native pixel resolution. The PSF Viewer's
    "true pixels" star and Convolution/Deconvolution's stellar PSF both come
    from here.

    Each (2*half+1)^2 cutout is centred on the rounded centroid, has the
    median of its 1-pixel border subtracted as background and is divided by
    its peak, so bright stars don't dominate the median and a neighbour in one
    cutout doesn't survive it. Cutouts that leave the image are skipped. Over
    max_stars detections, an even spread through the catalogue is used.
    Returns peak-normalised float32 (peak ~1), or None if no cutout fit.
    """
    img = np.ascontiguousarray(gray, dtype=np.float32)
    H, W = img.shape
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    if xs.size == 0:
        return None

    # Cap for speed -- 500 stamps is plenty to nail a median.
    if xs.size > max_stars:
        idx = np.linspace(0, xs.size - 1, max_stars).astype(int)
        xs = xs[idx]; ys = ys[idx]

    stamps = []
    for xi, yi in zip(xs, ys):
        cx = int(round(xi)); cy = int(round(yi))
        x0 = cx - half; x1 = cx + half + 1
        y0 = cy - half; y1 = cy + half + 1
        if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
            continue
        s = img[y0:y1, x0:x1]
        # Background from the 1-pixel edge of the stamp
        border = np.concatenate([s[0], s[-1], s[1:-1, 0], s[1:-1, -1]])
        bg = float(np.median(border))
        s  = s - bg
        pk = float(s.max())
        if pk > 0.0:
            stamps.append(s / pk)

    if not stamps:
        return None
    return np.median(np.stack(stamps, axis=0), axis=0).astype(np.float32)


def _to_luma(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2: return img.astype(np.float32, copy=False)
    r, g, b = img[...,0], img[...,1], img[...,2]
    return (0.2126*r + 0.7152*g + 0.0722*b).astype(np.float32)

def _cutout(arr, cy, cx, k):
    H, W = arr.shape
    y0 = int(round(cy)) - k//2
    x0 = int(round(cx)) - k//2
    y1, x1 = y0 + k, x0 + k
    if y0 < 0 or x0 < 0 or y1 > H or x1 > W:
        return None
    return arr[y0:y1, x0:x1].astype(np.float32, copy=False)

def _shift_patch(patch: np.ndarray, dy: float, dx: float) -> np.ndarray:
    """Shift a cutout by (dy, dx) pixels with a Fourier shift (sub-pixel)."""
    from scipy.ndimage import fourier_shift
    import numpy.fft as fft
    F = fft.fftn(patch)
    return fft.ifftn(fourier_shift(F, (dy, dx))).real.astype(np.float32)


def _subpixel_shift_to_center(patch: np.ndarray) -> np.ndarray:
    """Shift brightest-peak to exact center using Fourier shift (sub-pixel)."""
    from scipy.ndimage import fourier_shift
    import numpy.fft as fft
    k = patch.shape[0]
    # peak location
    yy, xx = np.unravel_index(np.argmax(patch), patch.shape)
    cy = (k-1)/2
    shift = (cy-yy, cy-xx)
    F = fft.fftn(patch)
    Fs = fourier_shift(F, shift)
    out = fft.ifftn(Fs).real.astype(np.float32)
    return out

def compute_psf_kernel_for_image(
    image: np.ndarray,
    *,
    ksize: int | None = 21,
    det_sigma: float = 6.0,
    max_stars: int = 60,
    max_ecc: float = 0.5,
    min_flux: float = 0.0,
    max_frac_saturation: float = 0.95,   # raw peak at this fraction of the frame's max = clipped
    return_info: bool = True,            # new: return (psf, info)
    target_stars: int = 1000,            # waterfall target (see detect_stars_waterfall)
    planes=None,                         # per-channel 2-D planes: (C,k,k) PSFs from one star set
) -> np.ndarray | tuple[np.ndarray, dict] | None:
    """
    Returns a normalized (ksize×ksize) PSF (or (psf, info) if return_info=True).
    - Detects stars via descending-sigma waterfall (fast on rich fields).
      det_sigma acts as the FLOOR of the waterfall; the ladder terminates
      early once target_stars well-formed detections are in hand, so a
      50k-star image doesn't burn seconds on shape fits we'll throw away.
    - Rejects saturated/elongated/low-flux sources.
    - Subpixel centers each cutout and median-combines.
    - Auto-selects ksize if None, or downsizes when stars are very small.
    - planes: detect on `image` (luma) once, then cut the same stars from each
      plane with its own background, and return a (C,k,k) stack. A star clipped
      in any plane is dropped from all, so the channels differ only by their
      real PSFs. Detecting per channel picked a different star set each time:
      on real NGC 660 R/G/B frames blue's PSF came out 17 % wider than red's
      though their stacks have the same FWHM, and it cost 3x the detection.
    """
    if image is None:
        return None
    img = _to_luma(image)
    info: dict = {}

    # Waterfall detection. Slot det_sigma in as the floor of the ladder so
    # that callers who genuinely need low-sigma get it, and higher det_sigma
    # values just skip cheaper rungs above them (no cost).
    ladder = tuple(s for s in (100.0, 50.0, 25.0, 12.0, 6.0, 3.0)
                   if s >= float(det_sigma))
    if not ladder:
        ladder = (float(det_sigma),)

    cat = detect_stars_waterfall(img, sigma_ladder=ladder,
                                 target_count=target_stars,
                                 quality_filter=True)
    if cat is None:
        return None

    a    = cat['a'].astype(np.float32, copy=False)
    b    = cat['b'].astype(np.float32, copy=False)
    flux = cat['flux'].astype(np.float32, copy=False)
    x    = cat['x']
    y    = cat['y']

    # Estimate typical FWHM in px from 'a' (use median of central bulk)
    good_a = a[np.isfinite(a) & (a > 0.5)]
    if good_a.size:
        sigma_med = float(np.median(good_a))
        fwhm_med  = 2.3548 * sigma_med
    else:
        sigma_med, fwhm_med = 1.2, 2.8  # fallback

    # Auto kernel size if None or wildly big vs star size
    if (ksize is None) or (ksize > int(6.0 * sigma_med) + 1):
        ksize = int(2 * np.ceil(3.0 * sigma_med) + 1)
        ksize = int(np.clip(ksize, 9, 25))  # clamp to practical window
    k = int(ksize) | 1  # enforce odd
    info.update({
        "ksize":         k,
        "fwhm_med_px":   fwhm_med,
        "sigma_stopped": cat.get('sigma_stopped'),
        "total_at_stop": cat.get('total_at_stop'),
    })

    # Shape / flux filter on top of the waterfall's quality filter. max_ecc holds while
    # most bright stars pass it; past that the cut follows the field's own shapes. On one
    # real sub, b/a >= 0.866 (ecc 0.5) passed only 15 % of ROUND stars (38 PSF stars;
    # 75 now), and 13 -> 6 -> 3 -> 1 as a common smear grew (76-78 now).
    shape_ok = np.isfinite(a) & np.isfinite(b) & (a > 0.5) & (b > 0.5) & (flux > min_flux)
    ba = b / np.maximum(a, 1e-9)
    ba_min = relative_roundness_floor(ba[shape_ok], flux[shape_ok],
                                      base=float(np.sqrt(max(0.0, 1.0 - float(max_ecc) ** 2))))
    info["min_axis_ratio"] = ba_min
    idx = np.where(shape_ok & (ba >= ba_min))[0]
    info["detected"] = int(cat['n'])

    if idx.size == 0:
        return None

    # Bright-ish first, cap
    idx = idx[np.argsort(-flux[idx])]
    idx = idx[:max_stars]

    # SEP-subtracted image for cutouts. The waterfall already subtracted
    # background inside detect_stars_waterfall, but only for detection --
    # rebuild it here so callers get a clean sky-subtracted cutout too.
    #
    # A clipped core reaches the frame's clip level or has a flat top. The
    # old test (centre/peak >= max_frac_saturation) fired on every
    # well-centred star -- its centre pixel IS its peak -- and on no clipped
    # one in particular: on real registered frames it threw away 27-43 of 60
    # good stars and kept those centred between pixels.
    srcs = [img] if planes is None else [np.ascontiguousarray(p, dtype=np.float32) for p in planes]
    datas, clips = [], []
    for p in srcs:
        datas.append(p - sep.Background(p).back())
        finite = p[np.isfinite(p)]
        clips.append(float(finite.max()) if finite.size else 0.0)

    stacks = [[] for _ in srcs]
    rejected = 0
    for i in idx:
        cy, cx = float(y[i]), float(x[i])
        cut = []
        for p, data, clip_level in zip(srcs, datas, clips):
            patch = _cutout(data, cy, cx, k)
            raw = _cutout(p, cy, cx, k)
            if patch is None or raw is None:
                break
            peak = float(np.max(patch))
            if peak <= 0:
                break
            if clip_level > 0 and float(np.max(raw)) >= max_frac_saturation * clip_level:
                break
            # Flat top: a sampled star has at most 4 near-equal top pixels (centred
            # on a pixel corner); a clipped core has a plateau.
            if int(np.count_nonzero(patch >= 0.99 * peak)) >= 5:
                break
            try:
                # Sub-pixel recentre on the detection centroid. Shifting the
                # brightest pixel to the centre (_subpixel_shift_to_center) only
                # moves whole pixels, so the median kept up to +-0.5 px of jitter.
                patch = _shift_patch(patch, int(round(cy)) - cy, int(round(cx)) - cx)
            except Exception:
                pass
            s = float(np.sum(patch))
            if s <= 0:
                break
            cut.append(patch / (s + EPS))
        if len(cut) != len(srcs):
            rejected += 1
            continue
        for st, pt in zip(stacks, cut):
            st.append(pt)

    info["rejected"] = int(rejected)
    info["used_stars"] = int(len(stacks[0]))

    if not stacks[0]:
        return None

    psfs = []
    for st in stacks:
        psf = np.median(np.stack(st, axis=0), axis=0).astype(np.float32, copy=False)
        s = float(psf.sum())
        if s <= 0:
            return None
        psfs.append(psf / (s + EPS))
    psf = psfs[0] if planes is None else np.stack(psfs, axis=0)
    return (psf, info) if return_info else psf


def _window_centroid(patch: np.ndarray, sigma: float, iters: int = 3) -> tuple[float, float]:
    """Gaussian-windowed centroid (SExtractor winpos style), offsets from the patch centre."""
    k = patch.shape[0]
    c = (k - 1) / 2.0
    yy, xx = np.mgrid[0:k, 0:k].astype(np.float64)
    p = np.clip(patch.astype(np.float64), 0.0, None)
    dy = dx = 0.0
    s2 = 2.0 * max(sigma, 0.5) ** 2
    for _ in range(iters):
        w = p * np.exp(-((yy - c - dy) ** 2 + (xx - c - dx) ** 2) / s2)
        tot = w.sum()
        if tot <= 0:
            return 0.0, 0.0
        ndy = float((w * (yy - c)).sum() / tot)
        ndx = float((w * (xx - c)).sum() / tot)
        if abs(ndy) > c or abs(ndx) > c:
            return 0.0, 0.0
        dy, dx = ndy, ndx
    return dy, dx


def psf_from_positions(
    image: np.ndarray,
    xs, ys,
    ksize: int,
    *,
    planes=None,
    fwhm_px: float = 3.0,
    max_stars: int = 80,
    max_frac_saturation: float = 0.95,
    clip_levels=None,
    bg_pad: int = 4,
    radial_wings: bool = True,
    bg_radii=None,
):
    """PSF of one frame from stars at KNOWN positions, with no detection pass.

    MFDeconv frames are registered, so their stars sit where the median seed's
    catalogue says. Detecting them again on every frame (SEP background + an
    extract waterfall, retried over a ladder of sigmas and kernel sizes) was
    most of the setup time, and on noisy or background-flattened frames it
    failed outright and fell back to a Gaussian.

    Per star: a local sky from the median of a ring just outside the k x k cut,
    the same clipped-core tests as compute_psf_kernel_for_image (raw peak at the
    clip level, or a flat top), a windowed centroid on this frame's own pixels
    (alignment residuals), a sub-pixel recentre, and a sum normalisation; the
    PSF is the median over stars. `image` is the detection plane (luma); with
    `planes`, the same stars are cut from each plane (the luma centroid for all,
    so channel registration is untouched) and a star clipped in any plane is
    dropped from all. Returns (psf, used) or (None, 0): psf is (k,k), or (C,k,k)
    with planes.
    """
    k = int(ksize) | 1
    h = k // 2
    srcs = [np.asarray(image)] if planes is None else [np.asarray(p) for p in planes]
    H, W = srcs[0].shape[-2:]
    if clip_levels is None:
        clip_levels = []
        for p in srcs:
            f = p[np.isfinite(p)] if p.dtype.kind == "f" else p
            clip_levels.append(float(np.max(f)) if f.size else 0.0)
    if bg_radii is not None:
        # sky from a ring BEYOND the star's halo (a ring just outside a small kernel
        # still holds halo light and takes it off the kernel's wings)
        r_out = max(int(bg_radii[1]), h + 2)
        yy, xx = np.mgrid[-r_out:r_out + 1, -r_out:r_out + 1]
        _rb = np.hypot(yy, xx)
        ring = (_rb >= float(bg_radii[0])) & (_rb < float(r_out))
    else:
        r_out = h + int(bg_pad)
        yy, xx = np.mgrid[-r_out:r_out + 1, -r_out:r_out + 1]
        ring = (np.maximum(np.abs(yy), np.abs(xx)) > h)
    sig = max(float(fwhm_px), 1.0) / 2.3548
    stacks = [[] for _ in srcs]
    for x, y in zip(xs, ys):
        if len(stacks[0]) >= int(max_stars):
            break
        cy, cx = int(round(float(y))), int(round(float(x)))
        if cy - r_out < 0 or cx - r_out < 0 or cy + r_out + 1 > H or cx + r_out + 1 > W:
            continue
        cut, ok = [], True
        for p, clip in zip(srcs, clip_levels):
            box = np.asarray(p[cy - r_out:cy + r_out + 1, cx - r_out:cx + r_out + 1], dtype=np.float32)
            if not np.all(np.isfinite(box)) or np.any(box[r_out - h:r_out + h + 1, r_out - h:r_out + h + 1] == 0.0):
                ok = False; break                       # no-data or non-finite inside the cut
            raw = box[r_out - h:r_out + h + 1, r_out - h:r_out + h + 1]
            if clip > 0 and float(raw.max()) >= max_frac_saturation * clip:
                ok = False; break
            patch = raw - float(np.median(box[ring]))
            peak = float(patch.max())
            if peak <= 0 or int(np.count_nonzero(patch >= 0.99 * peak)) >= 5:
                ok = False; break                       # no star here, or a clipped flat top
            cut.append(patch)
        if not ok:
            continue
        lum = cut[0] if planes is None else np.sum(cut, axis=0)
        dy, dx = _window_centroid(lum, sig)
        out = []
        for patch in cut:
            try:
                patch = _shift_patch(patch, -dy, -dx)
            except Exception:
                pass
            s = float(patch.sum())
            if s <= 0:
                ok = False; break
            out.append(patch / (s + EPS))
        if not ok:
            continue
        for st, pt in zip(stacks, out):
            st.append(pt)
    used = len(stacks[0])
    if used == 0:
        return None, 0
    psfs = []
    cc = np.arange(k, dtype=np.float64) - (k - 1) / 2.0
    ring = np.rint(np.hypot(*np.meshgrid(cc, cc, indexing="ij"))).astype(np.int64)
    r_core = int(np.ceil(0.75 * max(float(fwhm_px), 2.0))) + 1
    for st in stacks:
        psf = np.median(np.stack(st, axis=0), axis=0).astype(np.float64, copy=False)
        if radial_wings and h > r_core + 2:
            # Wings as the ring average of the median kernel, minus the outermost ring's
            # residual pedestal, BEFORE clipping. Clipping a noisy wing at zero keeps only its
            # positive half: a pedestal over the whole outer kernel, which the deconvolution
            # then pulls into the star (an undershoot ring that grew with kernel size, -0.7
            # sigma at 35 px on IC 410). The 2-D core (seeing, guiding) is kept as measured.
            nr = int(ring.max()) + 1
            cnt = np.bincount(ring.ravel(), minlength=nr)
            prof = np.bincount(ring.ravel(), weights=psf.ravel(), minlength=nr) / np.maximum(cnt, 1)
            ped = float(prof[h])                      # the ring at the kernel's edge is the pedestal
            prof = prof - ped
            prof[h:] = 0.0                            # nothing beyond the inscribed circle
            psf = np.where(ring >= r_core, prof[np.minimum(ring, nr - 1)], psf - ped)
        psf = np.clip(psf, 0.0, None).astype(np.float32)
        s = float(psf.sum())
        if s <= 0:
            return None, 0
        # Put the kernel's flux centroid on its centre: deconvolution moves the image
        # by any offset left there. The per-star windowed centroids align the cores
        # for a sharp median, but on an asymmetric PSF they are not the flux centroid.
        my = float((psf.sum(axis=1) * cc).sum() / s)
        mx = float((psf.sum(axis=0) * cc).sum() / s)
        if 0.005 < max(abs(my), abs(mx)) < 2.0:
            try:
                psf = np.clip(_shift_patch(psf, -my, -mx), 0.0, None)
                s = float(psf.sum())
            except Exception:
                pass
        psfs.append(psf / (s + EPS))
    return (psfs[0] if planes is None else np.stack(psfs, axis=0)), used
