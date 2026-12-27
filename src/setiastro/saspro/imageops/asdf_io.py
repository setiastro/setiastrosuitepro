# src/setiastro/saspro/imageops/asdf_io.py
# Copyright (c) Franklin Marek / SetiAstro (www.setiastro.com). GPLv3.
"""
ASDF reader for SASpro (read-only).

ASDF (Advanced Scientific Data Format) is a YAML tree plus binary array
blocks. It is the native format of the Nancy Grace Roman Space Telescope:
every Roman WFI product is an ASDF file with one `roman` node holding the
data model, e.g.

    roman:                       (wfi_image = Level 2, wfi_mosaic = Level 3)
      meta: {telescope, instrument: {name, detector, optical_element},
             exposure: {start_time, exposure_time, ...}, wcs: <GWCS>,
             wcsinfo: {ra_ref, dec_ref, s_region, ...}, photometry, ...}
      data: float32 (H, W)       DN/s (Level 2) or MJy/sr (flux-calibrated)
      dq:   uint32 (H, W)        data-quality bit flags
      err, var_*, ...            not read

What SASpro takes from a file:
  * the science array as float32 with its physical values kept, as SASpro
    does for float FITS. Pixels flagged DO_NOT_USE (DQ bit 0) become NaN,
    which load_image turns into 0.0 = no-data.
  * a fits.Header synthesized from the metadata (TELESCOP, INSTRUME,
    DETECTOR, FILTER, DATE-OBS, EXPTIME, BUNIT, ...), so naming, filter
    grouping and the rest of SASpro read it like a FITS header.
  * the WCS. Level 3 sky-cell images (wfi_mosaic, *_coadd.asdf) are tiles
    of a plain TAN projection, and meta.wcsinfo describes the tile in full,
    so exact FITS TAN cards are written from it with no extra package,
    after a check against the file's own footprint. Level 2 detector images
    keep their distortion only in the GWCS (a transform pipeline, not FITS
    cards); when the optional `gwcs` package is installed it is fitted as
    FITS TAN-SIP (degree 5 reproduces Roman's distortion exactly) and
    checked against the GWCS before it is attached. Without gwcs, RA/DEC
    and PIXSCALE hints from the file's footprint let the plate solver start
    close.

Opening needs only the `asdf` package (SASpro depends on asdf<5.4); Roman's
data blocks are lz4-compressed, which asdf decodes with the `lz4` package.
`gwcs` and `asdf-astropy` are optional and deliberately not shipped:
installing asdf-astropy makes astropy.table import asdf at startup, so any
asdf import problem would stop SASpro from opening at all. Without them the
times arrive as plain dicts and strings, which this reader parses. STScI's Roman
schema packages (roman_datamodels / rad) are NOT needed: without them asdf
hands back the Roman node as a plain dict, which is all this reader uses.

The array is passed through in its stored row order, exactly like the
equivalent FITS file, and the SIP header uses the same pixel convention,
so no ROWORDER card is written.
"""
from __future__ import annotations

import math
import re
import warnings

import numpy as np
from astropy.io import fits

# DQ bit 0, the same in Roman's and JWST's flag sets: "do not use this pixel".
DO_NOT_USE = 1

# A fitted SIP header is attached only when it agrees with the GWCS this well,
# and a sky-cell TAN header only when it meets the file's footprint this well.
_SIP_MAX_ERR_PX = 0.5

_warnings_quieted = False


def _quiet_asdf_warnings(asdf_mod) -> None:
    """Roman files name schema packages (rad, roman_datamodels) SASpro does
    not need; asdf warns about every one on every open. Silence those two
    categories once, process-wide: catch_warnings() is not thread-safe and
    load_image runs on worker threads."""
    global _warnings_quieted
    if _warnings_quieted:
        return
    exc = getattr(asdf_mod, "exceptions", None)
    for name in ("AsdfConversionWarning", "AsdfPackageVersionWarning"):
        cat = getattr(exc, name, None) if exc is not None else None
        if isinstance(cat, type) and issubclass(cat, Warning):
            warnings.filterwarnings("ignore", category=cat)
    _warnings_quieted = True


def _open(asdf_mod, filename):
    # memmap=False: arrays are copied out before the file closes. asdf < 3.1
    # spelled that copy_arrays=True.
    try:
        return asdf_mod.open(filename, lazy_load=True, memmap=False)
    except TypeError:
        return asdf_mod.open(filename, lazy_load=True, copy_arrays=True)


# --------------------------------------------------------------------------
# tree helpers
# --------------------------------------------------------------------------

def _get(node, *path, default=None):
    """node[path[0]][path[1]]... or default, for dicts and tagged dicts."""
    cur = node
    for key in path:
        if cur is None:
            return default
        try:
            cur = cur[key]
        except Exception:
            # roman_datamodels nodes (when that package is installed) are
            # attribute objects rather than dicts
            try:
                cur = getattr(cur, key)
            except Exception:
                return default
    return default if cur is None else cur


def _first(node, *paths, default=None):
    for p in paths:
        v = _get(node, *p)
        if _usable(v):
            return v
    return default


def _usable(v) -> bool:
    """Roman marks unknown values with '?' and -999999."""
    if v is None:
        return False
    if isinstance(v, str):
        return bool(v.strip()) and v.strip() != "?"
    if isinstance(v, bool):
        return True
    if isinstance(v, (int, np.integer)):
        return int(v) != -999999
    if isinstance(v, (float, np.floating)):
        return math.isfinite(float(v)) and float(v) != -999999.0
    return True


def _as_float(v):
    if hasattr(v, "unit") and hasattr(v, "value"):       # astropy Quantity
        v = v.value
    elif isinstance(v, dict) and "value" in v:           # raw quantity tag
        v = v["value"]
    try:
        f = float(v)
    except Exception:
        return None
    return f if (math.isfinite(f) and f != -999999.0) else None


def _as_time(v):
    """(ISO string, MJD or None) from an astropy Time or a raw time tag."""
    if v is None:
        return None, None
    try:
        t = v.utc
        return str(t.isot), float(t.mjd)
    except Exception:
        pass
    if isinstance(v, dict):
        v = v.get("value", None)
    if isinstance(v, (int, float, np.integer, np.floating)) and _usable(v) \
            and 10000.0 < float(v) < 100000.0:           # an MJD
        try:
            from astropy.time import Time
            t = Time(float(v), format="mjd", scale="utc")
            return str(t.isot), float(t.mjd)
        except Exception:
            return None, None
    if isinstance(v, str) and _usable(v):
        try:
            from astropy.time import Time
            t = Time(v.strip()).utc
            return str(t.isot), float(t.mjd)
        except Exception:
            return v.strip(), None
    return None, None


def _as_array(v):
    """(ndarray-like, unit or None) for a numeric 2-D/3-D science array."""
    unit = None
    if v is None:
        return None, None
    if hasattr(v, "unit") and hasattr(v, "value"):
        unit, v = str(v.unit), v.value
    elif isinstance(v, dict) and "value" in v:
        unit, v = v.get("unit"), v["value"]
        unit = str(unit) if unit is not None else None
    shape = getattr(v, "shape", None)
    dtype = getattr(v, "dtype", None)
    if shape is None or dtype is None:
        return None, None
    if np.dtype(dtype).kind not in "uif" or len(shape) not in (2, 3):
        return None, None
    return v, unit


def _largest_array(node, depth=0, seen=None):
    """The biggest numeric 2-D/3-D array anywhere in a (non-Roman) tree,
    judged from shape alone so no block is decompressed to choose."""
    if seen is None:
        seen = set()
    if depth > 6 or id(node) in seen:
        return None, None, 0
    seen.add(id(node))
    best = (None, None, 0)
    if isinstance(node, dict):
        items = list(node.values())
    elif isinstance(node, (list, tuple)):
        items = list(node)
    else:
        return best
    for v in items:
        arr, unit = _as_array(v)
        if arr is not None:
            n = int(np.prod(arr.shape))
            if n > best[2]:
                best = (arr, unit, n)
            continue
        if isinstance(v, (dict, list, tuple)):
            cand = _largest_array(v, depth + 1, seen)
            if cand[2] > best[2]:
                best = cand
    return best


# --------------------------------------------------------------------------
# WCS
# --------------------------------------------------------------------------

def _gwcs_to_sip(gw, nx: int, ny: int):
    """FITS TAN-SIP cards fitted to a GWCS, or (None, reason).

    The fit is asked for 0.01 px; on Roman WFI it lands on degree 5, which
    reproduces the distortion model exactly (degree 3, gwcs's default for
    0.25 px, is off by up to 0.11 px). The result is then checked against
    the GWCS on a grid that includes the edges, and dropped if it is worse
    than half a pixel: no WCS is better than a confidently wrong one."""
    if gw is None or not hasattr(gw, "to_fits_sip"):
        return None, "the file has no GWCS, or gwcs is not installed"
    bbox = ((-0.5, nx - 0.5), (-0.5, ny - 0.5))
    try:
        try:
            hdr = gw.to_fits_sip(bounding_box=bbox, max_pix_error=0.01,
                                 max_inv_pix_error=0.01)
        except TypeError:
            hdr = gw.to_fits_sip(bounding_box=bbox)
    except Exception as e:
        return None, f"SIP fit failed ({e})"
    try:
        from astropy.wcs import WCS
        xs = np.linspace(0, nx - 1, 21)
        ys = np.linspace(0, ny - 1, 21)
        gx, gy = np.meshgrid(xs, ys)
        gx, gy = gx.ravel(), gy.ravel()
        ra, dec = gw(gx, gy)
        ok = np.isfinite(ra) & np.isfinite(dec)
        if ok.sum() < 16:
            return None, "the GWCS gives no sky position over the image"
        px, py = WCS(hdr).all_world2pix(np.asarray(ra)[ok], np.asarray(dec)[ok], 0)
        err = float(np.nanmax(np.hypot(px - gx[ok], py - gy[ok])))
    except Exception as e:
        return None, f"could not check the SIP fit ({e})"
    if not math.isfinite(err) or err > _SIP_MAX_ERR_PX:
        return None, f"SIP fit disagrees with the GWCS by {err:.2f} px"
    order = int(hdr.get("A_ORDER", 0) or 0)
    kind = f"FITS SIP fit of the file's GWCS (order {order}," if order else "FITS TAN fit of the file's GWCS ("
    return hdr, f"{kind} max error {err:.3f} px)"


def _polygon_vertices(s_region):
    """(ra array, dec array) of an s_region 'POLYGON ICRS ra dec ...' with
    four corners, or None."""
    if not isinstance(s_region, str):
        return None
    nums = re.findall(r"[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?", s_region)
    try:
        vals = [float(n) for n in nums]
    except Exception:
        return None
    if len(vals) != 8:
        return None
    return np.asarray(vals[0::2]), np.asarray(vals[1::2])


def _skycell_tan(meta, nx: int, ny: int):
    """FITS TAN cards for a Roman sky-cell image (Level 3), or (None, reason).

    A sky cell is a tile of a gnomonic projection region, resampled with no
    distortion, and meta.wcsinfo describes it in full: the region's centre
    (ra_ref, dec_ref) sits at 0-based pixel (x_ref, y_ref) of this tile, at
    pixel_scale_ref degrees per pixel, axes set by rotation_matrix (RA runs
    to -x) and orientation_ref. So the WCS needs no GWCS evaluation. The
    cards are checked against the file's own footprint (s_region, the outer
    pixel edges) and dropped if a corner misses by more than half a pixel.
    Checked on program 1089 sky cells: 0.0 px on the footprint, Gaia stars
    within 0.2 px."""
    wi = _get(meta, "wcsinfo")
    if wi is None or str(_get(wi, "projection", default="") or "").strip().upper() != "TAN":
        return None, "not a TAN sky cell"
    vals = [_as_float(_get(wi, k)) for k in ("ra_ref", "dec_ref", "x_ref", "y_ref", "pixel_scale_ref")]
    if any(v is None or not math.isfinite(v) for v in vals) or not vals[4] > 0:
        return None, "not a TAN sky cell"
    ra0, dec0, x0, y0, scale = vals
    try:
        rot = np.asarray(_get(wi, "rotation_matrix"), dtype=float).reshape(2, 2)
        th = math.radians(_as_float(_get(wi, "orientation_ref")) or 0.0)
        cd = np.array([[math.cos(th), -math.sin(th)],
                       [math.sin(th), math.cos(th)]]) @ (rot * scale)
    except Exception:
        return None, "not a TAN sky cell"
    if not np.all(np.isfinite(cd)) or abs(float(np.linalg.det(cd))) <= 0.0:
        return None, "not a TAN sky cell"

    hdr = fits.Header()
    hdr["WCSAXES"] = (2, "Number of WCS axes")
    hdr["CTYPE1"] = ("RA---TAN", "Gnomonic projection")
    hdr["CTYPE2"] = ("DEC--TAN", "Gnomonic projection")
    hdr["CUNIT1"] = ("deg", "")
    hdr["CUNIT2"] = ("deg", "")
    hdr["CRVAL1"] = (ra0, "[deg] RA of the projection region centre")
    hdr["CRVAL2"] = (dec0, "[deg] Dec of the projection region centre")
    hdr["CRPIX1"] = (x0 + 1.0, "Pixel of CRVAL in this sky cell (1-based)")
    hdr["CRPIX2"] = (y0 + 1.0, "Pixel of CRVAL in this sky cell (1-based)")
    hdr["CD1_1"] = (float(cd[0, 0]), "[deg/px]")
    hdr["CD1_2"] = (float(cd[0, 1]), "[deg/px]")
    hdr["CD2_1"] = (float(cd[1, 0]), "[deg/px]")
    hdr["CD2_2"] = (float(cd[1, 1]), "[deg/px]")
    hdr["RADESYS"] = ("ICRS", "")

    poly = _polygon_vertices(_get(wi, "s_region"))
    if poly is None:
        return None, "the sky cell has no footprint to check its grid against"
    try:
        from astropy.wcs import WCS
        px, py = WCS(hdr).all_world2pix(poly[0], poly[1], 0)
        cx = np.array([-0.5, nx - 0.5, nx - 0.5, -0.5])
        cy = np.array([-0.5, -0.5, ny - 0.5, ny - 0.5])
        err = max(float(np.min(np.hypot(cx - x, cy - y))) for x, y in zip(px, py))
    except Exception as e:
        return None, f"could not check the sky-cell grid ({e})"
    if not math.isfinite(err) or err > _SIP_MAX_ERR_PX:
        return None, f"the sky-cell grid misses the file's footprint by {err:.2f} px"
    return hdr, f"sky-cell TAN grid from meta.wcsinfo (footprint {err:.3f} px)"


def _footprint_hints(s_region, nx: int, ny: int):
    """(ra, dec, arcsec/px) from an s_region 'POLYGON ICRS ra dec ...' with
    four corners, or None. Only used as plate-solve hints."""
    if not isinstance(s_region, str):
        return None
    nums = re.findall(r"[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?", s_region)
    try:
        vals = [float(n) for n in nums]
    except Exception:
        return None
    if len(vals) != 8:
        return None
    ra = np.radians(vals[0::2])
    dec = np.radians(vals[1::2])
    v = np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], 1)
    c = v.mean(0)
    c_ra = float(np.degrees(np.arctan2(c[1], c[0])) % 360.0)
    c_dec = float(np.degrees(np.arcsin(c[2] / np.linalg.norm(c))))
    # sides 0-1 and 2-3 run along one axis, 1-2 and 3-0 along the other
    def sep(i, j):
        return float(np.degrees(np.arccos(np.clip(np.dot(v[i], v[j]), -1.0, 1.0)))) * 3600.0
    a = 0.5 * (sep(0, 1) + sep(2, 3))
    b = 0.5 * (sep(1, 2) + sep(3, 0))
    # which pixel axis each side runs along is not certain; with a square
    # detector it does not matter, otherwise take the mean scale
    scale = 0.5 * (a / max(1, ny) + b / max(1, nx)) if nx != ny else 0.5 * (a + b) / nx
    if not (math.isfinite(scale) and scale > 0):
        return c_ra, c_dec, None
    return c_ra, c_dec, scale


# --------------------------------------------------------------------------
# header
# --------------------------------------------------------------------------

def _put(hdr: fits.Header, key: str, value, comment: str = "") -> None:
    if not _usable(value):
        return
    if isinstance(value, (np.floating, float)):
        value = float(value)
    elif isinstance(value, (np.integer,)):
        value = int(value)
    elif isinstance(value, str):
        value = value.strip().encode("ascii", "replace").decode("ascii")[:68]
    elif not isinstance(value, (bool, int)):
        value = str(value).encode("ascii", "replace").decode("ascii")[:68]
    try:
        hdr[key] = (value, comment)
    except Exception:
        pass


def _roman_header(hdr: fits.Header, node, unit, tag: str) -> None:
    meta = _get(node, "meta", default={})
    _put(hdr, "TELESCOP", _first(meta, ("telescope",), ("basic", "telescope")), "Telescope")
    _put(hdr, "INSTRUME", _first(meta, ("instrument", "name"), ("basic", "instrument")), "Instrument")
    _put(hdr, "DETECTOR", _first(meta, ("instrument", "detector")), "Detector")
    filt = _first(meta, ("instrument", "optical_element"), ("basic", "optical_element"),
                  ("instrument", "filter"))
    _put(hdr, "FILTER", filt, "Optical element")

    t0, mjd0 = _as_time(_first(meta, ("exposure", "start_time"), ("coadd_info", "time_first"),
                               ("basic", "time_first_mjd")))
    t1, _ = _as_time(_first(meta, ("exposure", "end_time"), ("coadd_info", "time_last")))
    _put(hdr, "DATE-OBS", t0, "Start of the exposure (UTC)")
    _put(hdr, "DATE-END", t1, "End of the exposure (UTC)")
    _put(hdr, "MJD-OBS", mjd0, "Start of the exposure (MJD, UTC)")

    exp = _as_float(_first(meta, ("exposure", "exposure_time"),
                           ("exposure", "effective_exposure_time"),
                           ("coadd_info", "exposure_time"),
                           ("coadd_info", "max_exposure_time"),
                           ("basic", "max_exposure_time")))
    _put(hdr, "EXPTIME", exp, "[s] Exposure time")
    _put(hdr, "EXPOSURE", exp, "[s] Exposure time")

    if not unit:
        if "mosaic" in tag or str(_get(meta, "cal_step", "flux", default="")).upper() == "COMPLETE":
            unit = "MJy/sr"
        elif "wfi_image" in tag:
            unit = "DN/s"
    _put(hdr, "BUNIT", unit, "Units of the data as stored in the file")
    _put(hdr, "PHOTMJSR", _as_float(_get(meta, "photometry", "conversion_megajanskys")),
         "[MJy/sr per DN/s] flux conversion")
    _put(hdr, "PIXAR_SR", _as_float(_get(meta, "photometry", "pixel_area")), "[sr] Pixel area")
    _put(hdr, "RA_TARG", _as_float(_get(meta, "pointing", "target_ra")), "[deg] Target RA")
    _put(hdr, "DEC_TARG", _as_float(_get(meta, "pointing", "target_dec")), "[deg] Target Dec")
    _put(hdr, "ORIGIN", _first(meta, ("origin",), ("basic", "origin")), "Institution that made the file")
    prog = _first(meta, ("program", "title"))
    _put(hdr, "PROGRAM", prog, "Program title")
    cal = _first(meta, ("calibration_software_name",))
    calv = _first(meta, ("calibration_software_version",))
    if cal or calv:
        hdr.add_history(f"Calibrated by {cal or ''} {calv or ''}".strip())


def _generic_header(hdr: fits.Header, tree, unit) -> None:
    meta = tree.get("meta") if isinstance(tree, dict) else None
    _put(hdr, "TELESCOP", _first(meta, ("telescope",), ("telescope", "name")), "Telescope")
    _put(hdr, "INSTRUME", _first(meta, ("instrument",), ("instrument", "name")), "Instrument")
    _put(hdr, "FILTER", _first(meta, ("filter",), ("instrument", "filter"),
                               ("instrument", "optical_element")), "Filter")
    t0, mjd0 = _as_time(_first(meta, ("date_obs",), ("exposure", "start_time"), ("date",)))
    _put(hdr, "DATE-OBS", t0, "Start of the exposure (UTC)")
    _put(hdr, "MJD-OBS", mjd0, "Start of the exposure (MJD, UTC)")
    _put(hdr, "EXPTIME", _as_float(_first(meta, ("exposure_time",), ("exposure", "exposure_time"))),
         "[s] Exposure time")
    _put(hdr, "BUNIT", unit, "Units of the data as stored in the file")


# --------------------------------------------------------------------------
# reader
# --------------------------------------------------------------------------

def _to_float_image(a: np.ndarray):
    """float32 image + SASpro bit-depth label. Floats keep their values (as
    float FITS does); integers are scaled the way FITS integers are."""
    kind, isz = a.dtype.kind, a.dtype.itemsize
    if kind == "f":
        label = "64-bit floating point" if isz == 8 else "32-bit floating point"
        return np.array(a, dtype=np.float32), label
    if a.dtype == np.uint8:
        return a.astype(np.float32) / 255.0, "8-bit"
    if a.dtype == np.uint16:
        return a.astype(np.float32) / 65535.0, "16-bit"
    data = a.astype(np.float32)
    lo, hi = float(np.nanmin(data)), float(np.nanmax(data))
    data = (data - lo) / (hi - lo) if hi > lo else np.zeros_like(data)
    return data, (f"{isz * 8}-bit {'unsigned' if kind == 'u' else 'signed'}")


def _arrange(img: np.ndarray, label: str) -> np.ndarray:
    img = np.squeeze(img)
    if img.ndim == 2:
        return img
    if img.ndim == 3:
        if img.shape[-1] in (3, 4) and min(img.shape[:2]) > 4:
            return img[..., :3]
        if img.shape[0] in (3, 4) and min(img.shape[1:]) > 4:
            return np.transpose(img[:3], (1, 2, 0))
    raise ValueError(
        f"The ASDF {label} is a {img.ndim}-D array of shape {tuple(img.shape)}, not an "
        "image. For Roman, open the calibrated file (_cal.asdf or a mosaic), not the "
        "raw ramps (_uncal.asdf).")


def read_asdf(filename: str):
    """Read the science image of an ASDF file.

    Returns (image float32, header fits.Header, bit_depth str, is_mono bool).
    Raises with a plain message when the file holds no image.
    """
    try:
        import asdf
    except ImportError as e:
        raise RuntimeError(
            "Opening .asdf files needs the 'asdf' package "
            "(pip install \"asdf<5.4\").") from e
    _quiet_asdf_warnings(asdf)

    hdr = fits.Header()
    with _open(asdf, filename) as af:
        tree = af.tree
        roman = tree.get("roman") if isinstance(tree, dict) else None
        if roman is not None and _get(roman, "data") is not None:
            node, kind = roman, "roman"
            tag = str(getattr(roman, "_tag", None) or getattr(roman, "tag", "") or "")
            arr, unit = _as_array(_get(roman, "data"))
        else:
            node, kind, tag = tree, "generic", ""
            arr, unit = _as_array(_get(tree, "data"))
            if arr is None:
                arr, unit, _ = _largest_array(tree)
        if arr is None:
            raise ValueError("No image array found in this ASDF file.")

        image, bit_depth = _to_float_image(np.asarray(arr))
        label = "Roman data array" if kind == "roman" else "data array"

        # DO_NOT_USE pixels -> NaN -> 0.0 (no-data) in load_image.
        dq_raw = _get(node, "dq")
        dq_shape = getattr(dq_raw, "shape", None)
        n_dnu = 0
        if dq_raw is not None and dq_shape is not None and tuple(dq_shape) == image.shape[:2] \
                and image.ndim == 2:
            dq = np.asarray(dq_raw)
            bad = (dq & DO_NOT_USE) != 0
            n_dnu = int(bad.sum())
            if n_dnu:
                image[bad] = np.nan

        image = _arrange(image, label)
        ny, nx = image.shape[:2]

        if kind == "roman":
            _roman_header(hdr, node, unit, tag)
            meta = _get(node, "meta", default={})
            gw = _get(meta, "wcs")
            s_region = _first(meta, ("wcsinfo", "s_region"), ("s_region",))
            ra_ref = _as_float(_first(meta, ("wcsinfo", "ra_ref"), ("wcsinfo", "ra")))
            dec_ref = _as_float(_first(meta, ("wcsinfo", "dec_ref"), ("wcsinfo", "dec")))
        else:
            _generic_header(hdr, tree, unit)
            gw = _first(tree, ("wcs",), ("meta", "wcs"))
            s_region, ra_ref, dec_ref = None, None, None

        # astropy WCS objects (asdf-astropy can store them) need no fit
        wcs_hdr, wcs_note = None, None
        try:
            from astropy.wcs import WCS as _AWCS
            if isinstance(gw, _AWCS):
                wcs_hdr, wcs_note = gw.to_header(relax=True), "FITS WCS stored in the file"
        except Exception:
            pass
        sky_note = None
        if wcs_hdr is None and kind == "roman":
            # sky cells: exact, from the metadata alone (no gwcs needed)
            wcs_hdr, sky_note = _skycell_tan(meta, nx, ny)
            if wcs_hdr is not None:
                wcs_note = sky_note
        if wcs_hdr is None:
            wcs_hdr, wcs_note = _gwcs_to_sip(gw, nx, ny)
            if wcs_hdr is None and sky_note and sky_note != "not a TAN sky cell":
                wcs_note = f"{sky_note}; {wcs_note}"

    hdr["NAXIS"] = (image.ndim, "Number of axes")
    hdr["NAXIS1"] = (nx, "Image width")
    hdr["NAXIS2"] = (ny, "Image height")

    hint = None
    if wcs_hdr is not None:
        for card in wcs_hdr.cards:
            if card.keyword in ("", "COMMENT", "HISTORY", "NAXIS", "NAXIS1", "NAXIS2"):
                continue
            value = card.value
            if isinstance(value, np.generic):      # gwcs writes numpy floats
                value = value.item()
            try:
                hdr[card.keyword] = (value, card.comment)
            except Exception:
                pass
        try:
            from astropy.wcs import WCS
            w = WCS(wcs_hdr)
            c = w.all_pix2world([[(nx - 1) / 2.0, (ny - 1) / 2.0]], 0)[0]
            scale = float(np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix)))) * 3600.0
            hint = (float(c[0]) % 360.0, float(c[1]), scale)
        except Exception:
            hint = None
    if hint is None:
        hint = _footprint_hints(s_region, nx, ny)
    if hint is None and ra_ref is not None and dec_ref is not None:
        hint = (ra_ref % 360.0, dec_ref, None)
    if hint is not None:
        _put(hdr, "RA", hint[0], "[deg] Image centre RA")
        _put(hdr, "DEC", hint[1], "[deg] Image centre Dec")
        if hint[2]:
            _put(hdr, "PIXSCALE", round(hint[2], 6), "[arcsec/px] Image scale")

    hdr.add_history(f"Read from ASDF by SASpro ({tag.rsplit('/', 1)[-1] or kind})")
    if n_dnu:
        hdr.add_history(f"{n_dnu} DO_NOT_USE pixels set to no-data (0)")
    hdr.add_history(f"WCS: {wcs_note}" if wcs_hdr is not None
                    else f"No WCS attached: {wcs_note}")
    print(f"[ASDF] {kind} {tag.rsplit('/', 1)[-1] or ''} {nx}x{ny} {bit_depth}, "
          f"BUNIT={hdr.get('BUNIT', '?')}, DO_NOT_USE={n_dnu}; "
          f"{'WCS: ' + wcs_note if wcs_hdr is not None else 'no WCS: ' + str(wcs_note)}")

    is_mono = image.ndim == 2
    return image, hdr, bit_depth, is_mono
