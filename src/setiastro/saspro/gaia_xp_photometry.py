# src/setiastro/saspro/gaia_xp_photometry.py
# SASpro - Copyright (c) Franklin Marek / www.setiastro.com. GPLv3.
"""
Johnson B, V and Cousins R magnitudes synthesised from the Gaia XP spectra in
the local library: a comparison-star catalog that needs no network. The AAVSO
export uses it when APASS and UCAC4 can't be reached, and the Magnitude tool
uses it as its primary catalog.

Method:
  1. Photon-counting integrals of each sampled XP spectrum through SASP_data's
     JOHNSON_B, JOHNSON_V and JOHNSON_R curves. JOHNSON_R is a Cousins-type R
     (centroid 660 nm), which is what AAVSO's R and TR mean.
  2. Vega-system zero points: the Pickles A0V template sets B-V = V-R = 0,
     and V = 0 is a flat 3.631e-11 W m^-2 nm^-1 (Bessell 1998).
  3. A linear colour term per band in the synthetic B-V, fitted separately
     for each Gaia release (its XP calibration differs) to Landolt (1992,
     2009) and Clem & Landolt (2013, 2016) standards:
       DR3, 2026-12-03, 3,736 standards with G <= 15:
         B  +0.0266 + 0.0743 (B-V)
         V  +0.0183 - 0.0055 (B-V)
         R  +0.0042 + 0.0342 (B-V)
       Scatter after the terms 0.015 / 0.011 / 0.010 mag, flat in G.
       DR4, 2026-12-05, 15,519 standards with G < 17:
         B  +0.0259 + 0.0822 (B-V)
         V  +0.0083 + 0.0106 (B-V)
         R  +0.0008 + 0.0308 (B-V)
       Scatter 0.016 / 0.011 / 0.011 mag; 0.015 / 0.011 / 0.011 at G 14-15,
       0.020 / 0.013 / 0.013 at G 16-17.
     Both hold in a split-half test; a quadratic term did not help. Without
     the terms, B ran 0.02 (blue stars) to 0.17-0.19 mag (red stars) faint of
     Landolt. DR3 terms on DR4 spectra would be off by up to 0.015 mag for red
     stars, so each spectrum takes its own release's terms.

APASS DR9 against these magnitudes, 8 fields, ~2,900 stars: about 0.04 mag
brighter in V, with field zero points that wander by 0.01-0.09 mag.

Neither release is usable brighter than G ~ 4 (Gaia saturates): against
Hipparcos (2026-12-05), synthetic B-V runs 0.06 (G 3.5-4) to 0.4-0.7 mag
(G < 3) too blue and V up to 1 mag faint. DSLR photometry of bright variables
uses comparison stars that bright.

No Qt here.
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# Stored on every star dict this module's magnitudes go into. Bump it when the
# passbands, zero points or colour terms change: a cached star without the
# current tag holds magnitudes from an older synthesis (is_stale_xp_star).
XP_SYNTH_VERSION = "jkc-2026-12-03"

# (offset, slope in synthetic B-V), added to the raw synthetic magnitude, per
# Gaia release of the spectrum. Files with no release tag are DR3.
_COLOUR_TERMS = {
    "DR3": {
        "B": (0.0266, 0.0743),
        "V": (0.0183, -0.0055),
        "R": (0.0042, 0.0342),
    },
    "DR4": {
        "B": (0.0259, 0.0822),
        "V": (0.0083, 0.0106),
        "R": (0.0008, 0.0308),
    },
}
_V0_FLUX_W_M2_NM = 3.631e-11       # f_lambda of a V = 0 star at V (Bessell 1998)

# For AAVSO NOTES on every row whose zero point used these magnitudes, so a
# reviewer knows what they are. No commas: NOTES is comma-delimited.
AAVSO_NOTE = ("Gaia XP comp mags = Johnson B/V and Cousins Rc synthesized from Gaia DR3/DR4 "
              "XP spectra and calibrated on Landolt standards (scatter 0.010-0.020 mag)")


def xp_catalog_label(lib=None) -> str:
    """'Gaia DR4 XP synthetic', naming the release of the installed library,
    for the catalog list in AAVSO NOTES ('Gaia DR3+DR4 XP synthetic' while a
    DR3 library is part way through its update)."""
    try:
        if lib is None:
            from setiastro.saspro.gaia_database import get_library
            lib = get_library()
        rels = sorted(lib.release_counts())
    except Exception:
        rels = []
    return f"Gaia {'+'.join(rels)} XP synthetic" if rels else "Gaia XP synthetic"


def is_stale_xp_star(star) -> bool:
    """True for a cached catalog star whose magnitudes came from an older Gaia
    XP synthesis. Before 2026-12-03 the Magnitude tool cached XP magnitudes
    that were about 1.3 mag too faint in V (Gaussian bands anchored to a
    Gaussian G), so those must never be used as comparison magnitudes."""
    return (isinstance(star, dict)
            and star.get("gaia_source_id") is not None
            and star.get("xp_synth") != XP_SYNTH_VERSION)


def _trapezoid_weights(x: np.ndarray) -> np.ndarray:
    """w such that w @ y is the trapezoid integral of y over x."""
    dx = np.diff(x)
    w = np.zeros_like(x)
    w[:-1] += 0.5 * dx
    w[1:] += 0.5 * dx
    return w


@lru_cache(maxsize=1)
def _synthesis_tables():
    """(W, zp): W is (3, n) photon-counting weights for B, V, R on the library's
    wavelength grid, zp the three Vega zero points, so that the raw magnitude
    is -2.5 log10(W @ flux) + zp."""
    from astropy.io import fits
    from setiastro.saspro.resources import _resource_path
    from setiastro.saspro.gaia_database import WL_GRID

    wl = np.asarray(WL_GRID, dtype=np.float64)                    # nm
    with fits.open(_resource_path("data/SASP_data.fits"), memmap=False) as hdul:
        def _on_grid(name, value_col):
            d = hdul[name].data
            x = np.asarray(d["WAVELENGTH"], dtype=np.float64) / 10.0   # Angstrom -> nm
            y = np.asarray(d[value_col], dtype=np.float64)
            o = np.argsort(x)
            return np.interp(wl, x[o], y[o], left=0.0, right=0.0)
        T = np.vstack([_on_grid(n, "THROUGHPUT")
                       for n in ("JOHNSON_B", "JOHNSON_V", "JOHNSON_R")])
        f_a0v = _on_grid("A0V", "FLUX")

    W = T * (wl * _trapezoid_weights(wl))[None, :]                 # photon counting
    s_flat_v = float(W[1] @ np.full_like(wl, _V0_FLUX_W_M2_NM))
    s_a0v = W @ f_a0v
    # V = 0 for the flat V-zero spectrum; A0V has B-V = V-R = 0.
    scale = s_a0v[1] / s_flat_v
    zp = 2.5 * np.log10(s_a0v / scale)
    return W, zp


def synth_jkc_matrix(flux: np.ndarray, release: Optional[str] = None) -> np.ndarray:
    """(n, 3) calibrated B, V, R for an (n, n_wl) stack of library spectra,
    all from one Gaia `release` (None = DR3, as untagged files are). Rows
    whose integrals are not positive come back NaN."""
    from setiastro.saspro.gaia_release import normalize_release
    terms = _COLOUR_TERMS.get(normalize_release(release) or "DR3", _COLOUR_TERMS["DR3"])
    W, zp = _synthesis_tables()
    F = np.asarray(flux, dtype=np.float64)
    if F.ndim == 1:
        F = F[None, :]
    S = F @ W.T                                                     # (n, 3)
    with np.errstate(divide="ignore", invalid="ignore"):
        m = np.where(S > 0, -2.5 * np.log10(np.where(S > 0, S, 1.0)), np.nan) + zp[None, :]
    c = m[:, 0] - m[:, 1]                                           # synthetic B-V
    for j, band in enumerate(("B", "V", "R")):
        a, b = terms[band]
        m[:, j] += a + b * c
    return m


def xp_jkc_for_sources(source_ids: Iterable[int], lib=None) -> Dict[int, Dict[str, float]]:
    """{source_id: {"B", "V", "R"}} for the ids the library has a spectrum for.
    Each spectrum is calibrated with its own release's colour terms; a library
    mid-upgrade answers from its DR4 files first."""
    if lib is None:
        from setiastro.saspro.gaia_database import get_library
        lib = get_library()
    want = list(dict.fromkeys(int(s) for s in source_ids if s is not None))
    batches: List[Tuple[Optional[str], List[int], List[np.ndarray]]] = []
    if hasattr(lib, "get_spectra"):                 # batched: a few queries per file
        try:
            rels = sorted(lib.release_counts(), reverse=True) or [None]
        except Exception:
            rels = [None]
        seen = set()
        for rel in rels:
            todo = [s for s in want if s not in seen]
            if not todo:
                break
            got = lib.get_spectra(todo) if rel is None else lib.get_spectra(todo, release=rel)
            ids = [s for s in todo if s in got]
            seen.update(ids)
            batches.append((rel, ids, [np.asarray(got[s], dtype=np.float64) for s in ids]))
    else:
        ids, rows = [], []
        for sid in want:
            spec = lib.get_spectrum(sid)
            if spec is None or spec.flux is None:
                continue
            ids.append(sid)
            rows.append(np.asarray(spec.flux, dtype=np.float64))
        batches.append((None, ids, rows))
    out = {}
    for rel, ids, rows in batches:
        if not ids:
            continue
        m = synth_jkc_matrix(np.vstack(rows), release=rel)
        for sid, (B, V, R) in zip(ids, m):
            if np.isfinite(B) and np.isfinite(V) and np.isfinite(R):
                out[sid] = {"B": float(B), "V": float(V), "R": float(R)}
    return out


def xp_jkc_near(coords: Sequence[Tuple[float, float]], radius_arcsec: float = 3.0,
                lib=None) -> Dict[int, dict]:
    """Nearest library star to each (ra, dec) within `radius_arcsec`, with its
    synthetic magnitudes: {input index: {"source_id", "ra", "dec", "gmag",
    "sep", "B", "V", "R"}}. Raises RuntimeError when no library is installed.

    The library stops at G 17 (DR4; DR3 at G 15), so a fainter star can pick
    up a brighter neighbour within the radius; the callers' MAD clipping of
    comparison zero points rejects those."""
    if lib is None:
        from setiastro.saspro.gaia_database import get_library
        lib = get_library()
    if not lib.installed_bands():
        raise RuntimeError("no local Gaia XP library is installed")
    coords = [(float(r), float(d)) for r, d in coords]
    if not coords:
        return {}
    # find_nearest_batch reads one RA/Dec box around everything it is given:
    # group by 1-degree cell so a field across RA 0/360 is not a whole-sky stripe.
    cells: Dict[Tuple[int, int], List[int]] = {}
    for i, (ra, dec) in enumerate(coords):
        cells.setdefault((int(math.floor(ra % 360.0)), int(math.floor(dec))), []).append(i)
    hits: Dict[int, Tuple[int, float]] = {}
    for idx in cells.values():
        got = lib.find_nearest_batch([coords[i] for i in idx], radius_arcsec=radius_arcsec)
        for k, hit in got.items():
            hits[idx[k]] = hit
    if not hits:
        return {}
    mags = xp_jkc_for_sources({sid for sid, _sep in hits.values()}, lib=lib)
    out: Dict[int, dict] = {}
    for i, (sid, sep) in hits.items():
        m = mags.get(sid)
        if m is None:
            continue
        info = lib.get_source_info(sid) or {}
        ra, dec = info.get("ra"), info.get("dec")
        if ra is None or dec is None:
            continue
        out[i] = {"source_id": int(sid), "ra": float(ra), "dec": float(dec),
                  "gmag": info.get("gmag"), "sep": float(sep), **m}
    return out


def _frame_boxes(w, width: int, height: int) -> List[Tuple[float, float, float, float]]:
    """RA/Dec boxes (ra_min, ra_max, dec_min, dec_max) covering a frame: one
    box, two when it straddles RA 0/360, a polar cap when a pole is inside."""
    n = 64
    t = np.linspace(0.0, 1.0, n)
    W1, H1 = float(width - 1), float(height - 1)
    xs = np.concatenate([t * W1, np.full(n, W1), (1 - t) * W1, np.zeros(n)])
    ys = np.concatenate([np.zeros(n), t * H1, np.full(n, H1), (1 - t) * H1])
    ra, dec = w.all_pix2world(xs, ys, 0)
    ok = np.isfinite(ra) & np.isfinite(dec)
    if not np.any(ok):
        return []
    ra, dec = np.asarray(ra)[ok] % 360.0, np.asarray(dec)[ok]
    pad = 0.01
    dlo, dhi = max(-90.0, float(dec.min()) - pad), min(90.0, float(dec.max()) + pad)
    for pole in (90.0, -90.0):
        try:
            px, py = w.all_world2pix(np.array([0.0]), np.array([pole]), 0)
            if 0 <= float(px[0]) < width and 0 <= float(py[0]) < height:
                return [(0.0, 360.0, dlo, 90.0) if pole > 0 else (0.0, 360.0, -90.0, dhi)]
        except Exception:
            pass
    cosd = max(1e-3, min(math.cos(math.radians(dlo)), math.cos(math.radians(dhi))))
    rpad = pad / cosd
    ru = ra[0] + ((ra - ra[0] + 180.0) % 360.0 - 180.0)        # unwrapped about one corner
    lo, hi = float(ru.min()) - rpad, float(ru.max()) + rpad
    if hi - lo >= 360.0:
        return [(0.0, 360.0, dlo, dhi)]
    if lo < 0.0:
        return [(lo + 360.0, 360.0, dlo, dhi), (0.0, hi, dlo, dhi)]
    if hi > 360.0:
        return [(lo, 360.0, dlo, dhi), (0.0, hi - 360.0, dlo, dhi)]
    return [(lo, hi, dlo, dhi)]


def xp_jkc_in_frame(wcs, width: int, height: int, lib=None, progress=None) -> List[dict]:
    """Every library star inside a width x height frame, with its synthetic
    magnitudes and 0-based pixel position: [{"source_id", "ra", "dec", "gmag",
    "x", "y", "B", "V", "R"}]. `progress(n)` is called with the star count
    before the spectra are read. Raises RuntimeError when no library is
    installed.

    The whole field, not the stars nearest a pixel grid: the Magnitude tool
    sampled a grid with a 5" radius until 2026-12-03 and so found 51% of the
    library stars on a 1.2"/px frame, 19% on 6248x4168 at 1"/px and 3% at
    3.5"/px."""
    if lib is None:
        from setiastro.saspro.gaia_database import get_library
        lib = get_library()
    if not lib.installed_bands():
        raise RuntimeError("no local Gaia XP library is installed")
    w = wcs.celestial if hasattr(wcs, "celestial") else wcs
    rows = {}
    for box in _frame_boxes(w, int(width), int(height)):
        for sid, ra, dec, g in lib.sources_in_box(*box):
            rows.setdefault(sid, (ra, dec, g))
    if not rows:
        return []
    sids = np.fromiter(rows.keys(), dtype=np.int64, count=len(rows))
    ra = np.array([rows[s][0] for s in sids], dtype=np.float64)
    dec = np.array([rows[s][1] for s in sids], dtype=np.float64)
    x, y = w.all_world2pix(ra, dec, 0)
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    inside = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (x < width) & (y >= 0) & (y < height)
    if not np.any(inside):
        return []
    if progress is not None:
        try:
            progress(int(np.count_nonzero(inside)))
        except Exception:
            pass
    mags = xp_jkc_for_sources(sids[inside].tolist(), lib=lib)
    out = []
    for i in np.flatnonzero(inside):
        sid = int(sids[i])
        m = mags.get(sid)
        if m is None:
            continue
        out.append({"source_id": sid, "ra": float(ra[i]), "dec": float(dec[i]),
                    "gmag": rows[sid][2], "x": float(x[i]), "y": float(y[i]), **m})
    return out


def aavso_coord_label(ra_deg: float, dec_deg: float) -> str:
    """'J151234.5-701234': a position-based star label within AAVSO's 20-character
    KNAME/CNAME limit, for stars with no short catalog name ("Gaia DR3 " plus
    a 19-digit id is 28 characters)."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    c = SkyCoord(float(ra_deg) * u.deg, float(dec_deg) * u.deg, frame="icrs")
    ra = c.ra.to_string(unit=u.hour, sep="", precision=1, pad=True)
    dec = c.dec.to_string(unit=u.deg, sep="", precision=0, pad=True, alwayssign=True)
    return f"J{ra}{dec}"
