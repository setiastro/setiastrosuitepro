#saspro/wcs_update.py
from __future__ import annotations
import numpy as np


def _get_header_from_meta(meta: dict):
    return (
        meta.get("original_header")
        or meta.get("fits_header")
        or meta.get("header")
    )


def _has_sip(header) -> bool:
    try:
        return any(k in header for k in ("A_ORDER", "B_ORDER", "AP_ORDER", "BP_ORDER"))
    except Exception:
        return False


def _strip_wcs_keys(hdr):
    """
    Remove ALL WCS-related cards from a header so we can re-write them cleanly.
    Covers CD matrix, PC matrix, CDELT, SIP forward (A/B) and inverse (AP/BP),
    and assorted projection keywords.
    """
    # Matched as whole WCS keyword shapes. Bare prefixes ("PS", "PC", "CD")
    # also deleted ordinary cards on every refit -- PixInsight's PSF* signal
    # estimates (PSFFLX00, PSFSGTYP, ...) among them. CROTA is old-style WCS:
    # left beside a new CD matrix it kept the pre-rotation angle.
    import re
    wcs_patterns = (
        r"(CTYPE|CUNIT|CDELT|CRPIX|CRVAL|CROTA)\d+[A-Z]?",
        r"(PC|CD|PV|PS)\d+_\d+[A-Z]?",
        r"(A|B|AP|BP)_(\d+_\d+|ORDER|DMAX)",
        r"PROJP\d+",
    )
    wcs_rx = re.compile("^(?:" + "|".join(wcs_patterns) + ")$")
    # Also strip these exact keys that astropy adds
    exact_strip = {"LONPOLE", "LATPOLE", "MJDREF", "WCSAXES", "RADESYS", "EQUINOX"}

    keys = list(hdr.keys())
    for k in keys:
        up = str(k).upper()
        if up in exact_strip or wcs_rx.match(up):
            try:
                del hdr[k]
            except KeyError:
                pass        # a duplicate card already went with the first delete


def _pixscale_rot_from_wcs(w):
    import numpy as _np
    if w.wcs.has_cd():
        CD = _np.array(w.wcs.cd)
    else:
        CDELT = _np.array(w.wcs.cdelt)
        PC = _np.array(w.wcs.pc) if w.wcs.pc is not None else _np.eye(2)
        CD = PC @ _np.diag(CDELT)
    sx = float(np.hypot(CD[0, 0], CD[1, 0])) * 3600.0
    sy = float(np.hypot(CD[0, 1], CD[1, 1])) * 3600.0
    theta = float(np.degrees(np.arctan2(-CD[1, 0], CD[0, 0])))
    return sx, sy, theta

def _wcs_appears_default(w) -> bool:
    """True if this WCS is astropy's PC=I, CDELT=1.0 deg fallback —
    i.e. the header had CTYPE/CRPIX/CRVAL but no CD/PC/CDELT matrix."""
    try:
        if w.wcs.has_cd():
            cd = np.array(w.wcs.cd)
            return bool(np.allclose(cd, np.eye(2), atol=1e-12))
        pc = np.array(w.wcs.pc) if w.wcs.pc is not None else np.eye(2)
        cdelt = np.array(w.wcs.cdelt)
        return bool(np.allclose(pc, np.eye(2), atol=1e-12)
                    and np.allclose(np.abs(cdelt), 1.0, atol=1e-12))
    except Exception:
        return False


def _try_float(hdr, keys):
    for k in keys:
        if k in hdr:
            try:
                v = float(hdr[k])
                if np.isfinite(v):
                    return v
            except (ValueError, TypeError):
                continue
    return None


def _try_bool(hdr, key):
    if key not in hdr:
        return False
    v = hdr[key]
    if isinstance(v, bool):   return v
    if isinstance(v, (int, float)): return bool(v)
    if isinstance(v, str):
        return v.strip().lower() in ("true", "t", "yes", "y", "1")
    return False


def _wcs_from_pixscale_posang(hdr):
    """Build a proper CD-matrix header from CTYPE/CRPIX/CRVAL + PIXSCALE + POSANGLE
    when the original header has no WCS matrix. Returns a fits.Header or None."""
    from astropy.io import fits
    try:
        pixscale = _try_float(hdr, ("PIXSCALE", "SCALE", "SECPIX", "SECPIX1", "PIXSZ"))
        if pixscale is None or pixscale <= 0:
            return None
        posang = _try_float(hdr, ("POSANGLE", "ORIENTAT", "CROTA2", "ANGLE"))
        if posang is None:
            posang = 0.0

        crpix1 = _try_float(hdr, ("CRPIX1",))
        crpix2 = _try_float(hdr, ("CRPIX2",))
        crval1 = _try_float(hdr, ("CRVAL1", "RA"))
        crval2 = _try_float(hdr, ("CRVAL2", "DEC"))
        if None in (crpix1, crpix2, crval1, crval2):
            return None

        flipped = _try_bool(hdr, "FLIPPED")
        s  = pixscale / 3600.0            # arcsec/px -> deg/px
        th = np.radians(posang)
        c, sn = np.cos(th), np.sin(th)
        # RA increases east (to the left) → CD1_1 is negative when not flipped
        sx = s if flipped else -s
        sy = s
        cd11, cd12 =  sx * c, -sx * sn
        cd21, cd22 =  sy * sn,  sy * c

        h = fits.Header()
        # keep SIP if any happens to be present
        for k, v in hdr.items():
            try:
                uk = str(k).upper()
                if uk.startswith(("A_", "B_", "AP_", "BP_")):
                    h[k] = v
            except Exception:
                pass
        h["WCSAXES"] = 2
        h["NAXIS"]   = 2
        h["CTYPE1"]  = str(hdr.get("CTYPE1", "RA---TAN"))
        h["CTYPE2"]  = str(hdr.get("CTYPE2", "DEC--TAN"))
        h["CUNIT1"]  = "deg"
        h["CUNIT2"]  = "deg"
        h["CRPIX1"]  = crpix1
        h["CRPIX2"]  = crpix2
        h["CRVAL1"]  = crval1
        h["CRVAL2"]  = crval2
        h["CD1_1"]   = cd11
        h["CD1_2"]   = cd12
        h["CD2_1"]   = cd21
        h["CD2_2"]   = cd22
        h["RADESYS"] = str(hdr.get("RADESYS", "ICRS"))
        return h
    except Exception:
        return None


def _best_wcs_source(metadata, hdr0):
    """Pick the best WCS to crop from.
    Priority: live WCS object → stored wcs_header → hdr0 as-is → rebuild from PIXSCALE/POSANGLE.

    A candidate whose scale agrees with hdr0's PIXSCALE (within 20%) is
    preferred. But a real matrix is never thrown away for disagreeing with
    PIXSCALE: that keyword is capture-software metadata, and after a plate
    solve it is routinely stale (focal length set wrong in the capture
    program, binning, drizzle) while the solution is the measured truth. It
    used to be, and the PIXSCALE/POSANGLE rebuild that replaced it assumes
    the parity (east left unless FLIPPED) and reads CROTA2 as its angle --
    so the cropped image came back mirrored on a mirrored optical train,
    and off in scale and rotation on every image. The rebuild now runs only
    when there is no real matrix at all (astropy's PC=I, CDELT=1 fallback
    does not count as one). Returns (WCS, header_used) or (None, None)."""
    from astropy.io import fits
    from astropy.wcs import WCS

    expected_scale = _try_float(hdr0, ("PIXSCALE", "SCALE", "SECPIX", "SECPIX1"))

    def _scale_ok(w):
        if expected_scale is None or expected_scale <= 0:
            return True
        try:
            sx, sy, _ = _pixscale_rot_from_wcs(w)
            return (abs(sx - expected_scale) / expected_scale < 0.2
                    and abs(sy - expected_scale) / expected_scale < 0.2)
        except Exception:
            return False

    candidates = []          # real (non-fallback) matrices, in priority order

    # 1) live WCS
    try:
        w_live = metadata.get("wcs")
        if w_live is not None and not _wcs_appears_default(w_live):
            candidates.append((w_live, w_live.to_header(relax=True)))
    except Exception:
        pass

    # 2) stored wcs_header
    try:
        wh = metadata.get("wcs_header")
        wh_hdr = None
        if isinstance(wh, fits.Header):
            wh_hdr = wh
        elif isinstance(wh, str):
            try:    wh_hdr = fits.Header.fromstring(wh)
            except Exception:
                try: wh_hdr = fits.Header.fromstring(wh, sep="\n")
                except Exception: wh_hdr = None
        elif isinstance(wh, dict):
            wh_hdr = fits.Header()
            for k, v in wh.items():
                try: wh_hdr[k] = v
                except Exception: pass
        if wh_hdr is not None:
            try:
                w_wh = WCS(wh_hdr, relax=True)
                if not _wcs_appears_default(w_wh):
                    candidates.append((w_wh, wh_hdr))
            except Exception:
                pass
    except Exception:
        pass

    # 3) hdr0 itself
    try:
        hdr_use = _coerce_header_to_2d(hdr0) if _needs_2d_coercion(hdr0) else hdr0
        w_h = WCS(hdr_use, relax=True)
        if not _wcs_appears_default(w_h) and w_h.has_celestial:
            candidates.append((w_h, hdr_use))
    except Exception:
        pass

    for w_c, h_c in candidates:
        if _scale_ok(w_c):
            return w_c, h_c
    if candidates:
        w_c, h_c = candidates[0]
        try:
            sx, sy, _ = _pixscale_rot_from_wcs(w_c)
            print(f"[WCS-CROP] header PIXSCALE {expected_scale:.4f}\"/px disagrees with the "
                  f"plate solution ({sx:.4f} x {sy:.4f}\"/px); keeping the plate solution.")
        except Exception:
            pass
        return w_c, h_c

    # 4) rebuild from PIXSCALE + POSANGLE -- only when there is no real matrix
    try:
        rebuilt = _wcs_from_pixscale_posang(hdr0)
        if rebuilt is not None:
            return WCS(rebuilt, relax=True), rebuilt
    except Exception:
        pass

    return None, None

def _needs_2d_coercion(hdr) -> bool:
    try:
        naxis = int(hdr.get("NAXIS", 2))
    except Exception:
        naxis = 2
    try:
        wcsaxes = int(hdr.get("WCSAXES", naxis))
    except Exception:
        wcsaxes = naxis
    return (naxis > 2) or (wcsaxes > 2)


def _coerce_header_to_2d(hdr):
    from astropy.io import fits
    h2 = fits.Header()
    for k, v in hdr.items():
        h2[k] = v
    h2["NAXIS"] = 2
    h2["WCSAXES"] = 2
    kill_prefixes = ("CRPIX3", "CRVAL3", "CDELT3", "CTYPE3", "CUNIT3")
    to_del = []
    for k in h2.keys():
        uk = k.upper()
        if uk in kill_prefixes:
            to_del.append(k)
        elif uk.startswith("CD3_") or uk.startswith("PC3_") or uk.startswith("PV3_") or uk.startswith("PS3_"):
            to_del.append(k)
    for k in to_del:
        del h2[k]
    return h2


def update_wcs_after_crop(metadata: dict, M_src_to_dst: np.ndarray, out_w: int, out_h: int) -> dict:
    """
    Refit a WCS (TAN or TAN-SIP) after a geometry transform (crop, rotate, rescale).

    Key fixes vs previous version:
    1. Strips ALL old WCS keys (including CD matrix, old SIP terms) before writing new ones.
    2. Re-fits inverse SIP (AP/BP) terms using astropy's sip_pix2foc / a second fit pass
       so round-trip pixel↔sky remains accurate.
    3. Updates metadata["wcs"] (the live astropy WCS object) so RA/Dec lookups don't
       use stale pre-transform coordinates.
    4. Removes the stale __wcs_debug__ entry from the previous transform.
    """
    debug = True

    try:
        from astropy.io import fits
        from astropy.wcs import WCS
        from astropy.wcs.utils import fit_wcs_from_points
        from astropy.coordinates import SkyCoord
        import astropy.units as u
    except Exception:
        if debug:
            print("[WCS-CROP] astropy not available; skipping WCS update.")
        return metadata

    hdr0 = _get_header_from_meta(metadata)
    if hdr0 is None:
        if debug:
            print("[WCS-CROP] No header found in metadata; skipping.")
        return metadata

    if not isinstance(hdr0, fits.Header):
        try:
            tmp = fits.Header()
            for k, v in dict(hdr0).items():
                try:
                    tmp[k] = v
                except Exception:
                    pass
            hdr0 = tmp
        except Exception:
            if debug:
                print("[WCS-CROP] Could not coerce header to fits.Header; skipping.")
            return metadata

    # ------------------------------------------------------------------
    # 1) Build the *old* WCS — pick the best available source
    # ------------------------------------------------------------------
    w_old, hdr_for_wcs = _best_wcs_source(metadata, hdr0)
    if w_old is None:
        if debug:
            print("[WCS-CROP] No usable WCS (no CD/PC matrix anywhere, "
                  "and no PIXSCALE/POSANGLE to rebuild from); skipping.")
        return metadata
    coerced = _needs_2d_coercion(hdr0)

    try:
        old_crval = (float(w_old.wcs.crval[0]), float(w_old.wcs.crval[1]))
        old_crpix = (float(w_old.wcs.crpix[0]), float(w_old.wcs.crpix[1]))
    except Exception:
        old_crval = (np.nan, np.nan); old_crpix = (np.nan, np.nan)
    try:
        old_sx, old_sy, old_rot = _pixscale_rot_from_wcs(w_old)
    except Exception:
        old_sx = old_sy = old_rot = float("nan")
        
    # ------------------------------------------------------------------
    # 2) dst->src inverse homography
    # ------------------------------------------------------------------
    try:
        M_dst_to_src = np.linalg.inv(M_src_to_dst)
    except Exception as e:
        if debug:
            print(f"[WCS-CROP] inv(M) failed: {e}")
        return metadata

    # ------------------------------------------------------------------
    # 3) Sample a dense grid across the output image
    #    Use more points for better SIP refitting
    # ------------------------------------------------------------------
    nx = min(40, max(8, out_w // max(1, out_w // 40)))
    ny = min(40, max(8, out_h // max(1, out_h // 40)))
    xs = np.linspace(0.5, out_w - 0.5, nx)
    ys = np.linspace(0.5, out_h - 0.5, ny)
    Xn, Yn = np.meshgrid(xs, ys)
    ones = np.ones_like(Xn)

    Xo_h = (M_dst_to_src[0, 0] * Xn + M_dst_to_src[0, 1] * Yn + M_dst_to_src[0, 2] * ones)
    Yo_h = (M_dst_to_src[1, 0] * Xn + M_dst_to_src[1, 1] * Yn + M_dst_to_src[1, 2] * ones)
    Wo_h = (M_dst_to_src[2, 0] * Xn + M_dst_to_src[2, 1] * Yn + M_dst_to_src[2, 2] * ones)
    Xo = Xo_h / Wo_h
    Yo = Yo_h / Wo_h

    # ------------------------------------------------------------------
    # 4) Old WCS → sky coords
    # ------------------------------------------------------------------
    try:
        sky = w_old.pixel_to_world(Xo, Yo)
        if not isinstance(sky, SkyCoord):
            sky = SkyCoord(sky.ra, sky.dec)
    except Exception:
        radec = w_old.wcs_pix2world(np.column_stack([Xo.ravel(), Yo.ravel()]), 0)
        sky = SkyCoord(
            radec[:, 0].reshape(Xo.shape),
            radec[:, 1].reshape(Yo.shape),
            unit="deg"
        )

    x_new = Xn.ravel()
    y_new = Yn.ravel()
    sky_flat = sky.reshape(x_new.shape)

    # ------------------------------------------------------------------
    # 5) SIP degree — preserve original order
    # ------------------------------------------------------------------
    use_sip = _has_sip(hdr_for_wcs)
    sip_degree = None
    if use_sip:
        try:
            sip_degree = int(hdr_for_wcs.get("A_ORDER", hdr_for_wcs.get("AP_ORDER", 3)))
        except Exception:
            sip_degree = 3

    # ------------------------------------------------------------------
    # 6) Fit NEW forward WCS
    # ------------------------------------------------------------------
    # Tangent point: where the OLD solution puts the new image's centre.
    # proj_point='center' builds it from the min/max longitude and latitude of
    # the points, which goes wrong when a field surrounds a celestial pole
    # (longitudes span 0-360): tested at dec -89.7 it left errors of minutes
    # of arc.
    try:
        cx, cy = (out_w - 1) / 2.0, (out_h - 1) / 2.0
        pc = M_dst_to_src @ np.array([cx, cy, 1.0])
        proj_pt = w_old.pixel_to_world(pc[0] / pc[2], pc[1] / pc[2])
        if not isinstance(proj_pt, SkyCoord):
            proj_pt = SkyCoord(proj_pt.ra, proj_pt.dec)
    except Exception:
        proj_pt = 'center'
    try:
        w_new = fit_wcs_from_points(
            (x_new, y_new),
            sky_flat,
            sip_degree=sip_degree,
            projection='TAN',
            proj_point=proj_pt
        )
        w_new.array_shape = (out_h, out_w)
    except Exception as e:
        if debug:
            print(f"[WCS-CROP] fit_wcs_from_points failed: {e}")
        return metadata

    # ------------------------------------------------------------------
    # 7) Fit inverse SIP (AP/BP) if we have forward SIP
    #    astropy's fit_wcs_from_points only fits A/B, not AP/BP.
    #    We refit AP/BP by inverting the forward transform on the same grid.
    # ------------------------------------------------------------------
    if use_sip and sip_degree is not None:
        try:
            from astropy.modeling.fitting import LinearLSQFitter
            from astropy.modeling.polynomial import Polynomial2D

            # sky → forward SIP pixel (what the new WCS predicts)
            pix_fwd = w_new.world_to_pixel(sky_flat)  # (2, ny*nx)
            # pix_fwd[0] = x predicted, pix_fwd[1] = y predicted

            # We want AP/BP such that:
            #   dx_ideal = sky→pure_TAN_pixel - CRPIX
            #   dx_sip   = dx_ideal + AP polynomial(dx_ideal, dy_ideal)  → gives back original grid
            # Since fit_wcs_from_points already chose a CRPIX, we just need
            # to embed AP/BP into the header via a secondary grid fit.
            # Simplest: use numpy polyfit on the residuals.

            crpix1 = float(w_new.wcs.crpix[0])
            crpix2 = float(w_new.wcs.crpix[1])

            # u, v = pixel coords relative to CRPIX (in the new image)
            u_obs = x_new - crpix1   # what we want to recover
            v_obs = y_new - crpix2

            # u_fwd, v_fwd = what the forward SIP gives us for the sky positions
            if isinstance(pix_fwd, (list, tuple)):
                u_fwd = np.asarray(pix_fwd[0]).ravel() - crpix1
                v_fwd = np.asarray(pix_fwd[1]).ravel() - crpix2
            else:
                u_fwd = np.asarray(pix_fwd).ravel()[::2] - crpix1
                v_fwd = np.asarray(pix_fwd).ravel()[1::2] - crpix2

            # Residual: observed - forward-predicted  (this is what AP/BP should correct)
            du = u_obs - u_fwd
            dv = v_obs - v_fwd

            # Fit polynomial AP(u_fwd, v_fwd) ≈ du  and BP ≈ dv
            # Build design matrix for 2D polynomial of degree sip_degree
            def _design_matrix_2d(u, v, deg):
                cols = []
                for n in range(deg + 1):
                    for m in range(deg + 1 - n):
                        cols.append((u ** n) * (v ** m))
                return np.column_stack(cols)

            def _fit_inv_sip(u, v, dz, deg):
                D = _design_matrix_2d(u, v, deg)
                coeffs, _, _, _ = np.linalg.lstsq(D, dz, rcond=None)
                return coeffs

            def _set_sip_coeffs(hdr, prefix, u_fwd, v_fwd, dz, deg):
                """Fit and write AP_i_j or BP_i_j coefficients into hdr."""
                coeffs = _fit_inv_sip(u_fwd, v_fwd, dz, deg)
                idx = 0
                for n in range(deg + 1):
                    for m in range(deg + 1 - n):
                        key = f"{prefix}_{n}_{m}"
                        val = float(coeffs[idx])
                        # Only write non-trivial coefficients
                        if abs(val) > 1e-30:
                            hdr[key] = val
                        idx += 1

            # We'll embed these into the new header after building it below
            # Store for use in step 8
            _inv_sip_data = (u_fwd, v_fwd, du, dv, sip_degree)

        except Exception as e:
            if debug:
                print(f"[WCS-CROP] Inverse SIP refit failed (non-fatal): {e}")
            _inv_sip_data = None
    else:
        _inv_sip_data = None

    # ------------------------------------------------------------------
    # 8) Build new header — start from a CLEAN copy of the original,
    #    strip ALL old WCS keys, then write the new WCS
    # ------------------------------------------------------------------
    new_hdr = hdr0.copy()
    _strip_wcs_keys(new_hdr)          # removes ALL old CD/PC/SIP/CRPIX/CRVAL etc.

    # Write new WCS cards
    wcards = w_new.to_header(relax=True)
    for k, v in wcards.items():
        try:
            new_hdr[k] = v
        except Exception:
            pass

    # Write inverse SIP if we computed it
    if _inv_sip_data is not None:
        try:
            u_fwd, v_fwd, du, dv, deg = _inv_sip_data

            def _write_inv_sip(hdr, prefix, u, v, dz, d):
                def _dm(u, v, deg):
                    cols = []
                    for n in range(deg + 1):
                        for m in range(deg + 1 - n):
                            cols.append((u ** n) * (v ** m))
                    return np.column_stack(cols)
                D = _dm(u, v, d)
                coeffs, _, _, _ = np.linalg.lstsq(D, dz, rcond=None)
                idx = 0
                for n in range(d + 1):
                    for m in range(d + 1 - n):
                        val = float(coeffs[idx])
                        if abs(val) > 1e-30:
                            hdr[f"{prefix}_{n}_{m}"] = val
                        idx += 1

            _write_inv_sip(new_hdr, "AP", u_fwd, v_fwd, du, deg)
            _write_inv_sip(new_hdr, "BP", u_fwd, v_fwd, dv, deg)
            new_hdr[f"AP_ORDER"] = deg
            new_hdr[f"BP_ORDER"] = deg
        except Exception as e:
            if debug:
                print(f"[WCS-CROP] Writing inverse SIP to header failed: {e}")

    # Ensure image size is correct
    new_hdr["NAXIS"] = 2
    new_hdr["NAXIS1"] = int(out_w)
    new_hdr["NAXIS2"] = int(out_h)

    # ------------------------------------------------------------------
    # 9) Residuals
    # ------------------------------------------------------------------
    try:
        sky_fit = w_new.pixel_to_world(x_new, y_new)
        sep = sky_flat.separation(sky_fit).arcsecond
        rms_arcsec = float(np.sqrt(np.mean(sep ** 2)))
        p50 = float(np.percentile(sep, 50))
        p95 = float(np.percentile(sep, 95))
    except Exception:
        rms_arcsec = p50 = p95 = float("nan")

    # After stats
    try:
        new_crval = (float(w_new.wcs.crval[0]), float(w_new.wcs.crval[1]))
        new_crpix = (float(w_new.wcs.crpix[0]), float(w_new.wcs.crpix[1]))
    except Exception:
        new_crval = (np.nan, np.nan)
        new_crpix = (np.nan, np.nan)
    try:
        new_sx, new_sy, new_rot = _pixscale_rot_from_wcs(w_new)
    except Exception:
        new_sx = new_sy = new_rot = float("nan")

    if debug:
        print("[WCS] === BEFORE ===")
        print(f"  CRVAL  (deg): {old_crval}")
        print(f"  CRPIX  (pix): {old_crpix}")
        print(f"  SCALE  (as/px): ({old_sx:.3f}, {old_sy:.3f})  ROT(deg): {old_rot:.3f}")
        print("[WCS] === AFTER  ===")
        print(f"  CRVAL  (deg): {new_crval}")
        print(f"  CRPIX  (pix): {new_crpix}   (image is {out_w}x{out_h})")
        print(f"  SCALE  (as/px): ({new_sx:.3f}, {new_sy:.3f})  ROT(deg): {new_rot:.3f}")
        print(f"  SIP degree: {sip_degree if use_sip else 'None (pure TAN)'}")
        print(f"  Inverse SIP (AP/BP): {'refit' if _inv_sip_data is not None else 'skipped'}")
        print(f"  Fit residuals (arcsec): RMS={rms_arcsec:.3f}  p50={p50:.3f}  p95={p95:.3f}")

    debug_summary = {
        "before": {
            "crval_deg": old_crval,
            "crpix_pix": old_crpix,
            "scale_as_per_pix": (old_sx, old_sy),
            "rot_deg": old_rot,
        },
        "after": {
            "crval_deg": new_crval,
            "crpix_pix": new_crpix,
            "scale_as_per_pix": (new_sx, new_sy),
            "rot_deg": new_rot,
            "sip_degree": (sip_degree if use_sip else None),
            "size": (int(out_w), int(out_h)),
        },
        "fit": {
            "rms_arcsec": rms_arcsec,
            "p50_arcsec": p50,
            "p95_arcsec": p95,
            "grid": (int(nx), int(ny)),
        },
        "coerced_to_2d": bool(coerced),
    }

    # ------------------------------------------------------------------
    # 10) Write back to metadata
    # ------------------------------------------------------------------
    out_meta = dict(metadata)
    out_meta["original_header"] = new_hdr

    # Update the live WCS object
    try:
        out_meta["wcs"] = w_new
    except Exception:
        pass

    # ← ADD THIS: update wcs_header to match the new WCS
    # Without this, coordinate lookups use the stale pre-transform wcs_header
    try:
        out_meta["wcs_header"] = w_new.to_header(relax=True)
    except Exception:
        pass

    # Remove stale debug entry from any previous transform
    out_meta.pop("__wcs_debug__", None)
    out_meta["__wcs_debug__"] = debug_summary

    return out_meta


# ---------------------------------------------------------------------------
# Pixel size, pixel scale, binning and Bayer pattern after a geometry change
# ---------------------------------------------------------------------------
# The WCS refit above runs only on plate-solved images, but these cards
# describe the pixels whether or not the image is solved. A bin-2 frame
# upscaled 2x used to keep XBINNING = 2 and the bin-2 XPIXSZ, so every later
# scale estimate (plate-solve hint, FOCALLEN write-back, Image Peeker) was off
# by the factor. Conventions, from real capture-software headers:
#   XPIXSZ / YPIXSZ, Instrument:Sensor:X/YPixelSize: one pixel of the image
#       as it is, binning included -> scaled with the pixel.
#   PIXSIZE1 / PIXSIZE2 (INDI): the native pixel; the effective one is
#       PIXSIZE x binning, and that product follows the pixel.
#   XBINNING / YBINNING, CCDXBIN, XBIN, Instrument:Camera:XBinning: whole
#       numbers, rounded and never below 1 (the stacking suite's rule).
#   PIXSCALE / SCALE / SECPIX (arcsec per pixel) scale with the pixel;
#       SECPIX1 / SECPIX2 per axis. FOCALLEN is the optics: never changed.
#   A 90-degree turn swaps every X / Y pair.
#   Bayer pattern, single-channel images only (stacked colour images keep
#       the camera's BAYERPAT as history): a flip, 90-degree turn or
#       whole-pixel crop moves which colour sits at pixel (0, 0), so the
#       pattern is recomputed; a resample leaves no mosaic, so the pattern
#       cards are removed and nothing tries to debayer the result.

_GEOM_BINNED_UM_PAIRS = (
    ("XPIXSZ", "YPIXSZ"),
    ("Instrument:Sensor:XPixelSize", "Instrument:Sensor:YPixelSize"),
)
_GEOM_BIN_PAIRS = (
    ("XBINNING", "YBINNING"),
    ("CCDXBIN", "CCDYBIN"),
    ("XBIN", "YBIN"),
    ("Instrument:Camera:XBinning", "Instrument:Camera:YBinning"),
)
_GEOM_NATIVE_UM_PAIR = ("PIXSIZE1", "PIXSIZE2")
_GEOM_SCALE_PAIRS = (("SECPIX1", "SECPIX2"),)
_GEOM_SCALE_SINGLES = ("PIXSCALE", "SCALE", "SECPIX")
_GEOM_BAYER_OFFSETS = ("XBAYROFF", "YBAYROFF")
_GEOM_DELETE = object()


def _geom_num(v):
    """A header value as a finite float, or None."""
    try:
        if isinstance(v, str):
            v = v.strip().strip("'").split()[0]
        f = float(v)
        return f if np.isfinite(f) else None
    except Exception:
        return None


def _geom_round(v: float) -> float:
    return float(f"{float(v):.10g}")


def _geom_differs(old, new) -> bool:
    # 1e-6: the arbitrary-rotation matrix is float32, so a pure rotation
    # measures its scale as 1 +- 1e-7 and would rewrite 4.63 as 4.6300005.
    o = _geom_num(old)
    return o is None or abs(o - float(new)) > 1e-6 * max(1.0, abs(o))


def _geom_jacobian(M_src_to_dst, out_w: int, out_h: int):
    """(J, Minv): J maps a one-pixel step in the output to the source-pixel
    step it covers (column 0 = output x, column 1 = output y), taken at the
    output centre so a perspective crop is measured where it matters."""
    M = np.asarray(M_src_to_dst, dtype=np.float64).reshape(3, 3)
    Minv = np.linalg.inv(M)
    x, y = (out_w - 1) / 2.0, (out_h - 1) / 2.0
    p = Minv @ np.array([x, y, 1.0])
    w = p[2]
    J = np.empty((2, 2))
    for r in range(2):
        for c in range(2):
            J[r, c] = (Minv[r, c] * w - p[r] * Minv[2, c]) / (w * w)
    return J, Minv


def _geom_whole_pixel_map(Minv):
    """(L, t) when the edit only moves whole pixels -- a flip, a 90-degree
    turn, a whole-pixel crop or shift -- so output (x, y) shows source
    L @ (x, y) + t exactly. None for anything that resamples."""
    if not np.allclose(Minv[2], (0.0, 0.0, 1.0), atol=1e-9):
        return None
    L, t = Minv[:2, :2], Minv[:2, 2]
    Lr, tr = np.rint(L), np.rint(t)
    if np.abs(L - Lr).max() > 1e-6 or np.abs(t - tr).max() > 1e-3:
        return None
    if np.abs(Lr).max() > 1 or abs(abs(np.linalg.det(Lr)) - 1.0) > 1e-9:
        return None
    return Lr.astype(int), tr.astype(int)


def _geom_card_changes(get, J, whole_map, single_channel: bool) -> dict:
    """{key: new value, or _GEOM_DELETE} for one header, read through
    get(key) -> value or None."""
    changes = {}

    def axes(vx, vy):
        # size of one output pixel along output x and y, in the units of vx / vy
        return (float(np.hypot(J[0, 0] * vx, J[1, 0] * vy)),
                float(np.hypot(J[0, 1] * vx, J[1, 1] * vy)))

    def pair_values(kx, ky):
        vx, vy = _geom_num(get(kx)), _geom_num(get(ky))
        if vx is None and vy is None:
            return None
        if vx is None:
            vx = vy
        if vy is None:
            vy = vx
        return vx, vy

    def put(key, new):
        old = get(key)
        if old is not None and _geom_differs(old, new):
            changes[key] = new

    new_bins = {}
    for kx, ky in _GEOM_BIN_PAIRS:
        v = pair_values(kx, ky)
        if v is None:
            continue
        nx, ny = axes(*v)
        bx, by = max(1, int(round(nx))), max(1, int(round(ny)))
        new_bins[kx], new_bins[ky] = (v[0], bx), (v[1], by)
        put(kx, bx)
        put(ky, by)

    for kx, ky in _GEOM_BINNED_UM_PAIRS + _GEOM_SCALE_PAIRS:
        v = pair_values(kx, ky)
        if v is None:
            continue
        nx, ny = axes(*v)
        put(kx, _geom_round(nx))
        put(ky, _geom_round(ny))

    # Native pixel x binning is the effective pixel; rescale the native size
    # so the product follows the pixel with the binning just written.
    v = pair_values(*_GEOM_NATIVE_UM_PAIR)
    if v is not None:
        def bin_of(axis):
            for pair in _GEOM_BIN_PAIRS[:3]:
                if pair[axis] in new_bins:
                    return new_bins[pair[axis]]
            return (1.0, 1)
        (obx, nbx), (oby, nby) = bin_of(0), bin_of(1)
        ex, ey = axes(v[0] * obx, v[1] * oby)
        put(_GEOM_NATIVE_UM_PAIR[0], _geom_round(ex / nbx))
        put(_GEOM_NATIVE_UM_PAIR[1], _geom_round(ey / nby))

    area = float(np.sqrt(abs(np.linalg.det(J))))
    for k in _GEOM_SCALE_SINGLES:
        old = _geom_num(get(k))
        if old is not None:
            put(k, _geom_round(old * area))

    if single_channel:
        try:
            from setiastro.saspro.bayer_utils import (
                _BAYER_KEYS, _PAT2MAT, _MAT2PAT, VALID_BAYER_PATTERNS,
                bayer_apply_xy_offset)
        except Exception:
            _BAYER_KEYS = ()
        pats = {}
        for k in _BAYER_KEYS:
            raw = get(k)
            if raw is not None and str(raw).strip().strip("'").upper() in VALID_BAYER_PATTERNS:
                pats[k] = str(raw).strip().strip("'").upper()
        if pats:
            offs = [int(_geom_num(get(k)) or 0) for k in _GEOM_BAYER_OFFSETS]
            present_offs = [k for k in _GEOM_BAYER_OFFSETS if get(k) is not None]
            if whole_map is None:
                for k in list(pats) + present_offs:
                    changes[k] = _GEOM_DELETE
            else:
                L, t = whole_map
                for k, pat in pats.items():
                    mat = _PAT2MAT[bayer_apply_xy_offset(pat, offs[0], offs[1])]
                    new = []
                    for yo in (0, 1):
                        row = []
                        for xo in (0, 1):
                            xs = L[0, 0] * xo + L[0, 1] * yo + t[0]
                            ys = L[1, 0] * xo + L[1, 1] * yo + t[1]
                            row.append(mat[ys & 1][xs & 1])
                        new.append(tuple(row))
                    new_pat = _MAT2PAT.get(tuple(new))
                    if new_pat is None:
                        continue
                    if new_pat != pat:
                        changes[k] = new_pat
                    for ko in present_offs:
                        if _geom_differs(get(ko), 0):
                            changes[ko] = 0
    return changes


def _geom_history_text(step_name: str, changes: dict) -> str:
    set_keys = sorted(k for k, v in changes.items() if v is not _GEOM_DELETE and ":" not in k)
    gone = sorted(k for k, v in changes.items() if v is _GEOM_DELETE)
    step = (str(step_name or "geometry change")
            .replace("×", "x").replace("°", " deg").replace("→", "->"))
    step = step.encode("ascii", "ignore").decode("ascii").strip() or "geometry change"
    parts = []
    if set_keys:
        parts.append("updated " + ", ".join(set_keys))
    if gone:
        parts.append("removed " + ", ".join(gone) + " (no Bayer mosaic left)")
    return f"SASpro {step}: " + "; ".join(parts)


def _geom_new_value(old, new):
    """`new` in the form the card had: a string stays a string."""
    if isinstance(old, str):
        return str(new) if isinstance(new, (int, str)) else f"{new:.10g}"
    return new


def _geom_fits_header(hdr, J, whole_map, single_channel, step_name):
    from astropy.io import fits

    def get(k):
        try:
            return hdr[k] if k in hdr else None
        except Exception:
            return None

    changes = _geom_card_changes(get, J, whole_map, single_channel)
    if not changes:
        return None
    out = hdr.copy()
    for k, v in changes.items():
        try:
            if v is _GEOM_DELETE:
                while k in out:
                    del out[k]
            else:
                out[k] = _geom_new_value(out[k], v)
        except Exception:
            pass
    try:
        # wrapped at spaces: astropy splits a long HISTORY mid-word
        line = ""
        for word in _geom_history_text(step_name, changes).split(" "):
            if line and len(line) + 1 + len(word) > 70:
                out.add_history(line)
                line = word
            else:
                line = f"{line} {word}" if line else word
        if line:
            out.add_history(line)
    except Exception:
        pass
    return out if isinstance(out, fits.Header) else None


def _geom_xisf_dict(d, J, whole_map, single_channel):
    """An XISF image dict ({FITSKeywords: {key: [{value, comment}]},
    XISFProperties: {id: {id, type, value}}}) or a plain {key: value} dict."""
    fk = d.get("FITSKeywords") if isinstance(d.get("FITSKeywords"), dict) else None
    pr = d.get("XISFProperties") if isinstance(d.get("XISFProperties"), dict) else None
    plain = fk is None and pr is None

    def get(k):
        if ":" in k:
            p = (pr or {}).get(k)
            return p.get("value") if isinstance(p, dict) else None
        if plain:
            return d.get(k)
        try:
            e = (fk or {}).get(k)
            return e[0].get("value") if e else None
        except Exception:
            return None

    changes = _geom_card_changes(get, J, whole_map, single_channel)
    if not changes:
        return None
    out = dict(d)
    if plain:
        for k, v in changes.items():
            if v is _GEOM_DELETE:
                out.pop(k, None)
            else:
                out[k] = _geom_new_value(out.get(k), v)
        return out
    new_fk = dict(fk) if fk is not None else None
    new_pr = dict(pr) if pr is not None else None
    for k, v in changes.items():
        if ":" in k:
            if new_pr is not None and isinstance(new_pr.get(k), dict) and v is not _GEOM_DELETE:
                new_pr[k] = dict(new_pr[k], value=v)
            continue
        if new_fk is None or k not in new_fk:
            continue
        if v is _GEOM_DELETE:
            new_fk.pop(k, None)
            continue
        entries = list(new_fk.get(k) or [{}])
        first = dict(entries[0]) if isinstance(entries[0], dict) else {}
        first["value"] = _geom_new_value(first.get("value", ""), v)
        new_fk[k] = [first] + entries[1:]
    if new_fk is not None:
        out["FITSKeywords"] = new_fk
    if new_pr is not None:
        out["XISFProperties"] = new_pr
    return out


def _geom_snapshot(snap, J, whole_map, single_channel):
    """The JSON header snapshot (__header_snapshot__); the Header panel shows
    it in preference to the live header."""
    fmt = snap.get("format")
    if fmt == "dict" and isinstance(snap.get("items"), dict):
        items = _geom_xisf_dict(snap["items"], J, whole_map, single_channel)
        return None if items is None else dict(snap, items=items)
    if fmt != "fits-cards" or not isinstance(snap.get("cards"), list):
        return None
    rows = snap["cards"]
    idx = {}
    for i, row in enumerate(rows):
        try:
            idx.setdefault(str(row[0]).upper(), i)
        except Exception:
            pass
    get = lambda k: rows[idx[k.upper()]][1] if k.upper() in idx else None
    changes = _geom_card_changes(get, J, whole_map, single_channel)
    if not changes:
        return None
    gone = {k.upper() for k, v in changes.items() if v is _GEOM_DELETE}
    out = []
    for row in rows:
        try:
            key = str(row[0]).upper()
        except Exception:
            out.append(row)
            continue
        if key in gone:
            continue
        hit = next((v for k, v in changes.items() if k.upper() == key), None)
        if hit is not None and idx.get(key) is not None and rows[idx[key]] is row:
            row = list(row)
            row[1] = _geom_new_value(row[1], hit)
        out.append(row)
    return dict(snap, cards=out)


_GEOM_HEADER_KEYS = ("original_header", "fits_header", "header", "wcs_header")


def geometry_keywords_after_transform(metadata: dict, M_src_to_dst, in_shape, out_shape,
                                      *, step_name: str = "") -> dict:
    """`metadata` with its pixel-size, pixel-scale, binning and Bayer-pattern
    cards following a pixel move (crop, flip, rotation, rescale, bin,
    upsample, Super Resolution). M_src_to_dst is the 3x3 map from source to
    output pixel coordinates; shapes are numpy image shapes.

    Covers every header a document may keep (original_header, fits_header,
    header, wcs_header, the JSON __header_snapshot__) and the XISF FITSKeywords
    and XISFProperties dicts. Returns a new dict holding edited COPIES -- undo
    snapshots share these header objects -- or `metadata` itself when nothing
    needed to change. WCS cards are left to update_wcs_after_crop; image size
    cards to doc_manager's size sync."""
    if not isinstance(metadata, dict) or M_src_to_dst is None:
        return metadata
    try:
        out_h, out_w = int(out_shape[0]), int(out_shape[1])
        J, Minv = _geom_jacobian(M_src_to_dst, out_w, out_h)
    except Exception as e:
        print(f"[GEOM-KEYS] bad transform, cards left alone: {e}")
        return metadata
    whole_map = _geom_whole_pixel_map(Minv)
    shape = tuple(in_shape or out_shape)
    single_channel = len(shape) == 2 or (len(shape) == 3 and shape[2] == 1)

    from astropy.io import fits
    updates, copies = {}, {}

    def edited(obj):
        if id(obj) in copies:
            return copies[id(obj)]
        new = None
        try:
            if isinstance(obj, fits.Header):
                new = _geom_fits_header(obj, J, whole_map, single_channel, step_name)
            elif isinstance(obj, dict):
                new = _geom_xisf_dict(obj, J, whole_map, single_channel)
            elif isinstance(obj, (list, tuple)) and obj and isinstance(obj[0], dict):
                # XISF image metadata list, the document's image first
                parts = [_geom_xisf_dict(x, J, whole_map, single_channel)
                         if isinstance(x, dict) else None for x in obj]
                if any(p is not None for p in parts):
                    new = [p if p is not None else x for p, x in zip(parts, obj)]
        except Exception as e:
            print(f"[GEOM-KEYS] {type(obj).__name__}: {e}")
        copies[id(obj)] = new
        return new

    for key in _GEOM_HEADER_KEYS + ("xisf_meta", "image_meta"):
        obj = metadata.get(key)
        if obj is None:
            continue
        new = edited(obj)
        if new is not None:
            updates[key] = new
    snap = metadata.get("__header_snapshot__")
    if isinstance(snap, dict):
        try:
            new = _geom_snapshot(snap, J, whole_map, single_channel)
            if new is not None:
                updates["__header_snapshot__"] = new
        except Exception as e:
            print(f"[GEOM-KEYS] header snapshot: {e}")
    if not updates:
        return metadata
    return {**metadata, **updates}


def metadata_after_geometry(metadata: dict, M_src_to_dst, in_shape, out_shape,
                            *, step_name: str = "") -> dict:
    """Everything a pixel-moving edit has to carry, for tools outside the
    Geometry menu: the WCS refit (plate-solved images only), the Lunar Solver
    placement, and the pixel-size / scale / binning / Bayer cards."""
    meta = dict(metadata or {})
    out_h, out_w = int(out_shape[0]), int(out_shape[1])
    try:
        meta = update_wcs_after_crop(meta, M_src_to_dst=M_src_to_dst, out_w=out_w, out_h=out_h)
    except Exception as e:
        print(f"[WCS-GEOM] WCS update failed for {step_name}: {e}")
    try:
        from setiastro.saspro.lunar_solver import lunar_solution_after_geometry
        meta = lunar_solution_after_geometry(meta, M_src_to_dst, (out_h, out_w),
                                             in_shape=tuple(in_shape)[:2])
    except Exception as e:
        print(f"[LUNAR-GEOM] placement update failed for {step_name}: {e}")
    try:
        meta = geometry_keywords_after_transform(meta, M_src_to_dst, in_shape, out_shape,
                                                 step_name=step_name)
    except Exception as e:
        print(f"[GEOM-KEYS] card update failed for {step_name}: {e}")
    return meta