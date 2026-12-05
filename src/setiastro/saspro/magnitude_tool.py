# src/setiastro/saspro/magnitude_tool.py
# SASpro Magnitude / Surface Brightness (mag/arcsec^2) — v0
#
# Assumptions:
#   - Image is LINEAR (like SFCC).
#   - Image is RGB float in [0,1] OR uint8 (we normalize). If you have other dtypes,
#     you can extend _to_float_rgb() the same way you do elsewhere.
#   - WCS header is available in doc.metadata["original_header"] (or similar) like SFCC.
#
# Strategy:
#   1) Reuse SFCC’s SIMBAD star_list pipeline (Fetch Stars) for catalog B/V/R mags + pixel coords.
#   2) Use SEP to detect stars (for centroid-ish matching and optional radius sanity).
#   3) Do aperture photometry (per channel) on the ORIGINAL linear image (not clamped/pedestal-removed).
#   4) Compute per-channel photometric zero point:
#          ZP = m_cat + 2.5 log10( flux / exptime )
#      (no gain required; ZP is in “mag per ADU/sec (or per normalized unit/sec)”)
#   5) For a user region (object rect + background rect), compute:
#        - integrated magnitude per channel
#        - surface brightness mag/arcsec^2 per channel (if pixscale known)
#
# Notes:
#   - This is intentionally “initial version”: no color-term modeling. You can add a color term later.
#   - Robustness: sigma-clip the ZP list per channel.

from __future__ import annotations

import math
import weakref
from dataclasses import dataclass
from typing import Optional, Dict, Any, List, Tuple

import numpy as np
import numpy.ma as ma

import sep
import time
from astropy.io import fits
from astropy.wcs import WCS
from astroquery.vizier import Vizier

from PyQt6.QtCore import Qt, QRect, QEvent, QPointF, QRectF, QTimer, QSettings, QCoreApplication, QT_TRANSLATE_NOOP, QSize
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QTabWidget, QWidget,
    QSpinBox, QDoubleSpinBox, QGroupBox, QFormLayout,QComboBox, QGraphicsPathItem, QGraphicsEllipseItem,
    QMessageBox, QApplication, QGraphicsView, QGraphicsScene, QGraphicsRectItem, QGraphicsItem, QListWidget, QListWidgetItem, QCheckBox, QInputDialog,
    QTableWidget, QTableWidgetItem, QLineEdit, QInputDialog,
    QFileDialog, QAbstractItemView, QHeaderView,
    QToolButton, QPlainTextEdit, QProgressBar, QScrollArea, QFrame,
)
from PyQt6 import sip
from PyQt6.QtGui import QImage, QPixmap, QPen, QColor, QPainter, QPainterPath, QPolygonF
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.simbad import Simbad
from astropy.wcs.wcs import NoConvergence
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
# IMPORTANT: use the centralized one (adjust import path to where you moved it)
from setiastro.saspro.sfcc import pickles_match_for_simbad
from setiastro.saspro import magnitude_regions as mreg
from setiastro.saspro import cds_health

# Reuse useful SFCC pieces
from setiastro.saspro.sfcc import non_blocking_sleep  # already used in SFCC; optional
from setiastro.saspro.backgroundneutral import auto_rect_box, auto_rect_50x50
from setiastro.saspro.imageops.stretch import stretch_color_image
# We *intentionally* do NOT reuse SFCC pedestal-removal/clamp for photometry.

from setiastro.saspro.help_support import make_help_button
from setiastro.saspro.widgets.factory_reset import (
    make_reset_button, snapshot_controls, restore_controls)
from setiastro.saspro.widgets.guide_hint import point_at
from setiastro.saspro.widgets.theme_colors import soft_text
from setiastro.saspro.widgets.action_prompt import Action, ask_action
# The one-click run button of SFCC / SSSC / NBExtract: accent "Measure", then
# a quiet "Measured ✓" until something relevant changes.
from setiastro.saspro.sfcc import (
    _RunButtonState, _primary_button_sheet, _grow_to_fit, _image_root)
# srand(1) before each detection: the same image always gives the same stars
# (and so the same zero points), as in SFCC and SSSC.
from setiastro.saspro.sfcc import _seed_sep_rng

import socket

import multiprocessing as mp
import queue
import traceback

from setiastro.saspro import photometry_aavso as aav

import webbrowser


def _tr(text: str) -> str:
    return QCoreApplication.translate("MagnitudeTool", text)


def _run_in_subprocess(timeout_s: float, target, *args, **kwargs):
    """
    Run `target(*args, **kwargs)` in a fresh subprocess (spawn-safe).
    If it hangs, terminate it. Returns target result or raises.
    """
    ctx = mp.get_context("spawn")  # safest on Windows/macOS
    q = ctx.Queue()

    p = ctx.Process(target=_subproc_entry, args=(q, target, args, kwargs))
    p.daemon = True
    p.start()
    p.join(timeout_s)

    if p.is_alive():
        p.terminate()
        p.join(2.0)
        raise TimeoutError(f"Catalog query timed out after {timeout_s:.1f}s (killed subprocess).")

    try:
        kind, payload = q.get_nowait()
    except queue.Empty:
        raise RuntimeError("Catalog subprocess ended without returning a result.")

    if kind == "ok":
        return payload

    err_msg, tb = payload
    # Full traceback goes to the console for debugging; the UI gets one line.
    try:
        import sys
        print(f"[Catalog subprocess error]\n{tb}", file=sys.stderr)
    except Exception:
        pass
    raise RuntimeError(err_msg)


class _EmptyCatalogResult(Exception):
    """Signal that a catalog query returned zero rows.

    Raised inside the retry-wrapped inner function so an empty payload is
    treated the same as a network error for retry purposes. The call site
    catches this after the final attempt to distinguish "genuinely empty
    field" (accept + cache) from "transient blip" (retry)."""
    pass


def _retry_with_backoff(fn, sleeps=(2, 4, 8, 12), sleep_fn=None, on_retry=None):
    """Call fn() with exponential-backoff retries on ANY exception.

    Between failed attempts, wait the next value in `sleeps` (seconds).
    After the last sleep is used, one final attempt is made and its
    exception (if any) propagates.

    Total attempts = len(sleeps) + 1. For the default sleeps=(2, 4, 8, 12)
    the schedule is:
        attempt 1 → sleep 2s → attempt 2 → sleep 4s → attempt 3
                 → sleep 8s → attempt 4 → sleep 12s → attempt 5 (last)

    `sleep_fn` defaults to time.sleep; pass a non-blocking Qt sleep to
    keep the UI responsive between attempts. `on_retry(attempt, wait_s,
    err)` is invoked BEFORE each sleep — use it to update UI status.
    Any exception in on_retry itself is swallowed so it never masks the
    real error.
    """
    if sleep_fn is None:
        sleep_fn = time.sleep
    n_attempts = len(sleeps) + 1
    last_err = None
    for attempt in range(1, n_attempts + 1):
        try:
            return fn()
        except Exception as e:
            last_err = e
            if attempt >= n_attempts:
                raise
            wait_s = float(sleeps[attempt - 1])
            if on_retry is not None:
                try:
                    on_retry(attempt, wait_s, e)
                except Exception:
                    pass
            sleep_fn(wait_s)
    # Unreachable: the loop always returns or raises.
    raise last_err  # type: ignore[misc]


def _row_get(tab_row, colname: str):
    try:
        return tab_row[colname]
    except Exception:
        return None

def _subproc_entry(q, target, args, kwargs):
    """
    Top-level worker entry for multiprocessing spawn (must be picklable).
    """
    try:
        out = target(*args, **kwargs)
        q.put(("ok", out))
    except Exception as e:
        q.put(("err", (str(e), traceback.format_exc())))


def _simbad_query_worker(center_ra_deg: float, center_dec_deg: float, radius_deg: float,
                        servers: list[str], hard_timeout_s: float, row_limit: int):
    # Import inside subprocess
    from astroquery.simbad import Simbad
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    # astroquery/astropy config validators require an INT timeout; a float
    # like 20.0 raises VdtTypeError. Coerce once, reuse everywhere.
    _timeout_i = int(round(float(hard_timeout_s)))

    try:
        from astroquery import conf as aq_conf
        aq_conf.timeout = _timeout_i
    except Exception:
        pass

    try:
        from astroquery.simbad import conf as simbad_conf
    except Exception:
        simbad_conf = None

    # Bound the timeout under every name astroquery has used. `TIMEOUT` was
    # renamed to `timeout` in astroquery 0.4.8, and Simbad reads its OWN
    # `astroquery.simbad.conf`, not the global `astroquery.conf` set above --
    # so setting just one of these can leave the call effectively unbounded
    # on some versions. Each assignment is guarded independently.
    for _setter in (
        lambda: setattr(Simbad, "TIMEOUT", _timeout_i),
        lambda: setattr(Simbad, "timeout", _timeout_i),
        lambda: setattr(simbad_conf, "timeout", _timeout_i),
    ):
        try:
            _setter()
        except Exception:
            pass

    center = SkyCoord(center_ra_deg * u.deg, center_dec_deg * u.deg, frame="icrs")

    def _host_of(server: str) -> str:
        s = str(server).replace("https://", "").replace("http://", "")
        return s.split("/")[0]

    def _configure_fields():
        # This makes a TAP capabilities network call in modern astroquery,
        # which is the exact call that fails when the endpoint is down. Doing
        # it per-mirror means a dead endpoint on one mirror is recoverable.
        Simbad.reset_votable_fields()
        try:
            Simbad.add_votable_fields("sp", "B", "V", "R", "ra", "dec")
        except Exception:
            # legacy field names (older astroquery)
            Simbad.add_votable_fields("sp", "flux(B)", "flux(V)", "flux(R)", "ra(d)", "dec(d)")

    last_err = None
    for server in (servers or []):
        host = _host_of(server)

        # Fast reachability probe: skip a dead/DNS-broken mirror in ~3s instead
        # of letting a stalled TLS handshake ride the subprocess out to its kill.
        if not _tcp_reachable(host, 443, timeout_s=3.0):
            last_err = RuntimeError(f"{host}: not reachable (DNS/connect failed)")
            continue

        try:
            # Not `simbad_conf.server = server`: conf.server only takes
            # astroquery's two built-in hosts, so a third mirror raised, was
            # swallowed, and the query went to the previous host while this
            # loop reported trying the new one. apply_server registers the
            # mirror and says whether the module-level Simbad now uses it.
            if not cds_health.apply_server(server):
                last_err = RuntimeError(
                    f"{host}: astroquery could not be pointed at this mirror")
                continue
            # Clear the cached TAP client so the new server actually
            # takes effect (astroquery caches the TapPlus endpoint
            # on first use and won't rebind otherwise).
            _reset_simbad_tap_cache()

            Simbad.ROW_LIMIT = int(row_limit)
            _configure_fields()

            tab = Simbad.query_region(center, radius=radius_deg * u.deg)
            if tab is None:
                last_err = RuntimeError(f"{host}: query returned no table")
                continue

            cds_health.note_success()
            return {
                "colnames": list(tab.colnames),
                "rows": [{c: tab[i][c] for c in tab.colnames} for i in range(len(tab))],
            }
        except Exception as e:
            last_err = e
            # Record the failure in the shared breaker so SFCC, SSSC, WIMI
            # and the exoplanet tool all learn about this outage without
            # each rediscovering it. note_failure only trips on
            # connection-class errors, so a bad field name or a 5xx does
            # not disable SIMBAD for the rest of the session.
            cds_health.note_failure(e, context=f"magnitude/query_region/{host}")
            continue

    raise RuntimeError(_classify_simbad_error(last_err))

def _simbad_query_direct(center_ra_deg: float, center_dec_deg: float, radius_deg: float,
                         servers: list, hard_timeout_s: float, row_limit: int):
    """In-process SIMBAD region query. Same signature and payload shape as
    the old _simbad_query_worker (see below) but runs in the parent process
    directly — no subprocess, no re-import of magnitude_tool.py on every
    attempt. Astroquery's Simbad.TIMEOUT is the timeout of record; the
    subprocess wrapper wasn't buying anything that couldn't handle.

    Rotates through `servers` in order, doing a fast TCP reachability probe
    before each attempt to skip DNS-broken mirrors in ~3s instead of
    waiting for a stalled TLS handshake.

    Returns a dict {"colnames": [...], "rows": [{col: value, ...}, ...]}
    on success. Raises RuntimeError(_classify_simbad_error(last_err)) on
    total failure — the caller's retry loop handles retry timing.
    """
    from astroquery.simbad import Simbad
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    # astroquery/astropy config validators require an INT timeout; a float
    # like 20.0 raises VdtTypeError. Coerce once, reuse everywhere.
    _timeout_i = int(round(float(hard_timeout_s)))

    try:
        from astroquery import conf as aq_conf
        aq_conf.timeout = _timeout_i
    except Exception:
        pass

    try:
        from astroquery.simbad import conf as simbad_conf
    except Exception:
        simbad_conf = None

    # Bound the timeout under every name astroquery has used. `TIMEOUT` was
    # renamed to `timeout` in astroquery 0.4.8, and Simbad reads its OWN
    # `astroquery.simbad.conf`, not the global `astroquery.conf` set above --
    # so setting just one of these can leave the call effectively unbounded
    # on some versions. Each assignment is guarded independently.
    for _setter in (
        lambda: setattr(Simbad, "TIMEOUT", _timeout_i),
        lambda: setattr(Simbad, "timeout", _timeout_i),
        lambda: setattr(simbad_conf, "timeout", _timeout_i),
    ):
        try:
            _setter()
        except Exception:
            pass

    center = SkyCoord(center_ra_deg * u.deg, center_dec_deg * u.deg, frame="icrs")

    def _host_of(server: str) -> str:
        s = str(server).replace("https://", "").replace("http://", "")
        return s.split("/")[0]

    def _configure_fields():
        # This can make a TAP capabilities network call in modern astroquery,
        # which is the exact call that fails when the endpoint is down.
        # Doing it per-mirror means a dead endpoint on one mirror is
        # recoverable via the next mirror.
        Simbad.reset_votable_fields()
        try:
            Simbad.add_votable_fields("sp", "B", "V", "R", "ra", "dec")
        except Exception:
            # legacy field names (older astroquery)
            Simbad.add_votable_fields("sp", "flux(B)", "flux(V)", "flux(R)", "ra(d)", "dec(d)")

    last_err = None
    for server in (servers or []):
        host = _host_of(server)

        # Fast reachability probe: skip a dead/DNS-broken mirror in ~3s
        # instead of waiting for a stalled TLS handshake to time out.
        if not _tcp_reachable(host, 443, timeout_s=3.0):
            last_err = RuntimeError(f"{host}: not reachable (DNS/connect failed)")
            continue

        try:
            # Not `simbad_conf.server = server`: conf.server only takes
            # astroquery's two built-in hosts, so a third mirror raised, was
            # swallowed, and the query went to the previous host while this
            # loop reported trying the new one. apply_server registers the
            # mirror and says whether the module-level Simbad now uses it.
            if not cds_health.apply_server(server):
                last_err = RuntimeError(
                    f"{host}: astroquery could not be pointed at this mirror")
                continue
            # Clear the cached TAP client so the new server actually
            # takes effect (astroquery caches the TapPlus endpoint
            # on first use and won't rebind otherwise).
            _reset_simbad_tap_cache()

            Simbad.ROW_LIMIT = int(row_limit)
            _configure_fields()

            tab = Simbad.query_region(center, radius=radius_deg * u.deg)
            if tab is None:
                last_err = RuntimeError(f"{host}: query returned no table")
                continue

            cds_health.note_success()
            return {
                "colnames": list(tab.colnames),
                "rows": [{c: tab[i][c] for c in tab.colnames} for i in range(len(tab))],
            }
        except Exception as e:
            last_err = e
            # Record the failure in the shared breaker so SFCC, SSSC, WIMI
            # and the exoplanet tool all learn about this outage without
            # each rediscovering it. note_failure only trips on
            # connection-class errors, so a bad field name or a 5xx does
            # not disable SIMBAD for the rest of the session.
            cds_health.note_failure(e, context=f"magnitude/query_region/{host}")
            continue

    raise RuntimeError(_classify_simbad_error(last_err))


def _simbad_via_vizier(center_ra_deg: float, center_dec_deg: float, radius_deg: float,
                       hard_timeout_s: float, row_limit: int):
    """Fallback: query VizieR's SIMBAD mirror (catalog I/345/simbad) when
    the primary SIMBAD path is unreachable. VizieR is separate CDS
    infrastructure — different DNS records, different servers — so a bad
    hour on simbad.cds.unistra.fr doesn't necessarily take this path down.

    Returns the same payload shape as _simbad_query_direct:
        {"colnames": [...], "rows": [{col: value, ...}, ...]}
    ...with column names normalized to SIMBAD's schema so the existing
    _fetch_simbad_stars_and_cache row parser works unchanged.

    Never wedges the GUI — astroquery's timeout is set explicitly.
    """
    from astroquery.vizier import Vizier
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    _timeout_i = int(round(float(hard_timeout_s)))

    center = SkyCoord(center_ra_deg * u.deg, center_dec_deg * u.deg, frame="icrs")

    # Same fast reachability check the SIMBAD leg does. Without it a
    # Strasbourg-wide outage costs a full `timeout` here on every attempt,
    # which is the bulk of the wait once the SIMBAD leg has been
    # short-circuited by the breaker. DNS-broken or refused comes back in
    # ~3 s instead.
    _vizier_host = "vizier.cds.unistra.fr"
    try:
        from astroquery.vizier import conf as _vz_conf
        _srv = str(getattr(_vz_conf, "server", "") or "")
        if _srv:
            _vizier_host = _srv.replace("https://", "").replace(
                "http://", "").split("/")[0]
    except Exception:
        pass

    if not _tcp_reachable(_vizier_host, 443, timeout_s=3.0):
        raise RuntimeError(
            f"VizieR SIMBAD mirror unreachable: {_vizier_host} "
            f"not reachable (DNS/connect failed)")

    v = Vizier(
        columns=["Main_ID", "RAJ2000", "DEJ2000", "OTypes", "SpType",
                 "Umag", "Bmag", "Vmag", "Rmag", "Imag"],
        row_limit=int(row_limit),
        timeout=_timeout_i,
    )

    try:
        result = v.query_region(center, radius=radius_deg * u.deg,
                                catalog="I/345/simbad")
    except Exception as e:
        raise RuntimeError(f"VizieR SIMBAD mirror unreachable: {e}")

    if not result or len(result) == 0 or len(result[0]) == 0:
        return {"colnames": [], "rows": []}

    tab = result[0]

    # Map VizieR schema → SIMBAD schema so _fetch_simbad_stars_and_cache's
    # existing _pick_col aliases (ra/dec/b/v/r/sp/main_id/otype) match.
    _colmap = {
        "Main_ID": "main_id",
        "MAIN_ID": "main_id",
        "RAJ2000": "ra",
        "DEJ2000": "dec",
        "OTypes":  "otype",
        "OTYPE":   "otype",
        "SpType":  "sp",
        "Bmag":    "B",
        "Vmag":    "V",
        "Rmag":    "R",
        "Umag":    "U",
        "Imag":    "I",
    }

    rows = []
    for i in range(len(tab)):
        row = {}
        for c in tab.colnames:
            key = _colmap.get(c, c)
            row[key] = tab[i][c]
        rows.append(row)

    colnames = list(rows[0].keys()) if rows else []
    return {"colnames": colnames, "rows": rows}


def _reset_simbad_tap_cache():
    """Clear astroquery's cached SIMBAD TAP client so a subsequent
    `conf.server = new_host` assignment actually takes effect.

    Astroquery caches its PyVO TapPlus client on first `query_region` /
    `query_object` call and reuses that client for the lifetime of the
    process; the cache is not invalidated by changing `conf.server`.  This
    walks the known cache locations across astroquery versions and clears
    each one that exists.  Cheap and side-effect-free if there is nothing
    cached yet.  Never raises.
    """
    try:
        from astroquery.simbad import Simbad
        # Class-level caches used across 0.4.7..0.4.11
        for attr in ("_tap", "_TAP", "_tap_service", "_tap_handler", "_client"):
            if hasattr(Simbad, attr):
                try:
                    setattr(Simbad, attr, None)
                except Exception:
                    pass
        # Some versions stash it on a private module singleton.
        try:
            import astroquery.simbad.core as _sc
            for attr in ("_tap", "_TAP", "_tap_service"):
                if hasattr(_sc, attr):
                    try:
                        setattr(_sc, attr, None)
                    except Exception:
                        pass
        except Exception:
            pass
    except Exception:
        # Astroquery not importable in this context — nothing to reset.
        pass


def _classify_vizier_error(err) -> str:
    """Turn a raw VizieR/APASS exception into a short, user-facing reason."""
    if err is None:
        return "VizieR query failed (unknown error)."
    s = str(err)
    low = s.lower()
    if "timeout" in low or "timed out" in low:
        return ("VizieR timed out — the APASS server is slow or down "
                "(it has had recent outages). Try again later.")
    if any(t in low for t in ("connection", "refused", "reset", "broken pipe")):
        return "VizieR connection failed (server down or network issue). Try again later."
    if any(t in low for t in ("name or service", "getaddrinfo", "dns", "resolve")):
        return "VizieR connection failed (DNS or network issue). Try again later."
    if "500" in low or "502" in low or "503" in low or "504" in low:
        return "VizieR returned a server error (temporary outage). Try again later."
    if "empty" in low or "index" in low:
        return "VizieR returned no rows for this field."
    return f"VizieR query failed: {s.splitlines()[0]}"

def _classify_simbad_error(err) -> str:
    """Turn a raw SIMBAD/pyvo exception into a short, user-facing reason."""
    if err is None:
        return "SIMBAD query failed (unknown error)."
    s = f"{type(err).__name__}: {err}"
    low = s.lower()
    if "dalservice" in low or "capabilities" in low:
        return ("SIMBAD is unreachable (the service capabilities endpoint failed). "
                "The server may be down or blocked by your network — try again later.")
    if "timeout" in low or "timed out" in low:
        return "SIMBAD timed out (server slow or unreachable). Try again later."
    if any(k in low for k in ("connection", "dns", "getaddrinfo", "name or service", "failed to resolve")):
        return "SIMBAD connection failed (DNS or network issue). Try again later."
    if "not reachable" in low:
        return f"SIMBAD mirrors were not reachable ({err})."
    return f"SIMBAD query failed: {s.splitlines()[0]}"

def _tcp_reachable(host: str, port: int, timeout_s: float = 2.0) -> bool:
    """
    Fast reachability check that catches DNS failures + connect stalls.
    This is *not* a full HTTP check; it's enough to avoid UI hangs.
    """
    try:
        # create_connection does DNS + connect and obeys timeout_s
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except Exception:
        return False


# ---------------------------- helpers ----------------------------

def _unmask_num(x):
    try:
        if x is None:
            return None
        if ma.isMaskedArray(x) and ma.is_masked(x):
            return None
        return float(x)
    except Exception:
        return None


def _to_float_image(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img)
    if a.ndim == 2:
        # mono
        if a.dtype == np.uint8:
            return (a.astype(np.float32) / 255.0).astype(np.float32, copy=False)
        return a.astype(np.float32, copy=False)

    if a.ndim == 3:
        if a.shape[2] == 1:
            return _to_float_image(a[..., 0])
        if a.shape[2] >= 3:
            a = a[..., :3]
            if a.dtype == np.uint8:
                return (a.astype(np.float32) / 255.0).astype(np.float32, copy=False)
            return a.astype(np.float32, copy=False)

    raise ValueError("Unsupported image shape for magnitude tool.")

def _mask_sum(img_f: np.ndarray, mask: np.ndarray):
    m = mask.astype(bool)
    if img_f.ndim == 2:
        return float(np.sum(img_f[m], dtype=np.float64))
    else:
        v = img_f[..., :3][m]
        return v.reshape(-1, 3).sum(axis=0).astype(np.float64)

def _mask_area(mask: np.ndarray) -> int:
    return int(np.count_nonzero(mask))

def _build_wcs_and_pixscale(header) -> Tuple[Optional[WCS], Optional[float]]:
    if header is None:
        return None, None
    try:
        hdr = header.copy()
    except Exception:
        try:
            hdr = fits.Header(header)
        except Exception:
            return None, None

    try:
        wcs = WCS(hdr, naxis=2, relax=True)
    except Exception:
        return None, None

    pixscale = None
    try:
        wcs2 = wcs.celestial if hasattr(wcs, "celestial") else wcs
        psm = wcs2.pixel_scale_matrix
        pixscale = float(np.hypot(psm[0, 0], psm[1, 0]) * 3600.0)  # arcsec/px
    except Exception:
        pixscale = None

    return wcs, pixscale

def _rect_pixels(img_f: np.ndarray, rect: QRect) -> np.ndarray:
    H, W = img_f.shape[:2]
    x0 = max(0, rect.left()); y0 = max(0, rect.top())
    x1 = min(W, rect.right() + 1); y1 = min(H, rect.bottom() + 1)
    if x1 <= x0 or y1 <= y0:
        return np.array([], dtype=np.float32)
    patch = img_f[y0:y1, x0:x1]
    return patch.reshape(-1, 3) if (img_f.ndim == 3) else patch.reshape(-1)

def _bg_stats(img_f: np.ndarray, bg_rect: QRect):
    p = _rect_pixels(img_f, bg_rect)
    if p.size == 0:
        return None
    # robust: median + MAD->sigma
    if img_f.ndim == 2:
        med = float(np.median(p))
        mad = float(np.median(np.abs(p - med)))
        sigma = 1.4826 * mad
        mean = float(np.mean(p))
        return {"mean": mean, "median": med, "sigma": sigma}
    else:
        med = np.median(p, axis=0)
        mad = np.median(np.abs(p - med), axis=0)
        sigma = 1.4826 * mad
        mean = np.mean(p, axis=0)
        return {"mean": mean.astype(float), "median": med.astype(float), "sigma": sigma.astype(float)}

_LOGC = 2.5 / math.log(10.0)  # 1.085736...

def _mag_err_from_flux(flux: float, flux_err: float, zp_err: float) -> Optional[float]:
    if not (flux > 0) or flux_err is None or zp_err is None:
        return None
    # clamp
    flux_err = max(0.0, float(flux_err))
    return float(math.sqrt(zp_err*zp_err + (_LOGC * (flux_err / float(flux)))**2))

def _mu_err_from_flux(flux: float, flux_err: float, zp_err: float) -> Optional[float]:
    # same functional form as magnitude; dividing by area doesn't change relative error in flux
    return _mag_err_from_flux(flux, flux_err, zp_err)


def _sigma_clip(vals: np.ndarray, sigma: float = 2.5, iters: int = 3,
                return_mask: bool = False):
    v_all = np.asarray(vals, dtype=np.float64)
    finite = np.isfinite(v_all)
    v = v_all[finite]
    if v.size < 3:
        if return_mask:
            # everything finite is "kept" when we can't meaningfully clip
            return v, finite.copy()
        return v

    # Track which of the finite entries survive, in the finite-subset frame.
    keep_finite = np.ones(v.size, dtype=bool)
    idx = np.arange(v.size)      # indices into the finite subset that remain
    cur = v
    for _ in range(max(1, int(iters))):
        med = np.median(cur)
        sd = np.std(cur)
        if not np.isfinite(sd) or sd <= 0:
            break
        keep = np.abs(cur - med) <= sigma * sd
        if keep.sum() == cur.size:
            break
        # map this round's keep back onto the finite-subset mask
        keep_finite[idx[~keep]] = False
        idx = idx[keep]
        cur = cur[keep]
        if cur.size < 3:
            break

    if return_mask:
        # lift the finite-subset mask back into the full input frame
        full_mask = np.zeros(v_all.shape, dtype=bool)
        full_mask[np.where(finite)[0][keep_finite]] = True
        return cur, full_mask
    return cur

def _estimate_fwhm_from_sources(sources: np.ndarray, clip_sigma: float = 2.5) -> Optional[float]:
    """
    Estimate scene FWHM in pixels from SEP source second-moment semi-axes.
    SEP 'a' is the RMS radius along the major axis (Gaussian sigma equivalent).
    FWHM ≈ 2.35 * 2 * a  (factor of 2: SEP a is semi-axis, not full-width half).
    Returns None if sources is empty or result is implausible.
    """
    if sources is None or len(sources) == 0:
        return None
    try:
        a = np.asarray(sources["a"], dtype=np.float64)
        a = a[np.isfinite(a) & (a > 0.3) & (a < 50.0)]
        if a.size < 3:
            return None
        # sigma-clip to reject saturated/cosmic-ray outliers
        a = _sigma_clip(a, sigma=clip_sigma, iters=3)
        if a.size == 0:
            return None
        fwhm = float(2.35 * 2.0 * np.median(a))
        # sanity clamp: 1.5–30 px is a reasonable range for astrophotos
        return float(np.clip(fwhm, 1.5, 30.0))
    except Exception:
        return None

def _detect_sources(gray: np.ndarray, sigma: float = 5.0) -> np.ndarray:
    gray = np.asarray(gray, dtype=np.float32)
    bkg = sep.Background(gray)
    data_sub = gray - bkg.back()
    err = float(bkg.globalrms)
    _seed_sep_rng()          # same stars every run (see sfcc._seed_sep_rng)
    sources = sep.extract(data_sub, float(sigma), err=err)
    return sources


def _match_starlist_to_sources(star_list: List[dict], sources: np.ndarray, max_dist_px: float = 3.0) -> List[dict]:
    if sources is None or len(sources) == 0:
        return []
    sx = sources["x"].astype(np.float64)
    sy = sources["y"].astype(np.float64)

    # precompute nearest catalog index for each source (mutual requirement)
    cat_xy = []
    for st in star_list:
        x0 = float(st.get("x", np.nan))
        y0 = float(st.get("y", np.nan))
        if np.isfinite(x0) and np.isfinite(y0):
            cat_xy.append((x0, y0))
        else:
            cat_xy.append((np.nan, np.nan))
    cat_xy = np.asarray(cat_xy, dtype=np.float64)

    # source -> nearest catalog
    src_to_cat = np.full(len(sx), -1, dtype=int)
    src_to_d2  = np.full(len(sx), np.inf, dtype=np.float64)

    for j in range(len(sx)):
        dx = cat_xy[:, 0] - sx[j]
        dy = cat_xy[:, 1] - sy[j]
        d2 = dx*dx + dy*dy
        i = int(np.nanargmin(d2))
        src_to_cat[j] = i
        src_to_d2[j] = float(d2[i])

    out = []
    r2max = float(max_dist_px)**2

    # catalog -> nearest source, but require mutual
    for i, st in enumerate(star_list):
        x0, y0 = cat_xy[i]
        if not (np.isfinite(x0) and np.isfinite(y0)):
            continue
        dx = sx - x0
        dy = sy - y0
        j = int(np.argmin(dx*dx + dy*dy))
        d2 = float(dx[j]*dx[j] + dy[j]*dy[j])
        if d2 <= r2max and src_to_cat[j] == i and src_to_d2[j] <= r2max:
            out.append({"star": st, "src": sources[j], "x": float(sx[j]), "y": float(sy[j])})
    return out

def _aperture_photometry_mono(img_f, xs, ys, r_ap, r_in, r_out):
    """
    Per-star aperture photometry for mono images.
    r_ap, r_in, r_out may be scalars OR arrays (one value per star).
    """
    x = np.ascontiguousarray(np.asarray(xs, dtype=np.float64))
    y = np.ascontiguousarray(np.asarray(ys, dtype=np.float64))
    plane = np.ascontiguousarray(np.asarray(img_f, dtype=np.float32))
    N = len(x)

    r_ap_arr  = np.broadcast_to(np.asarray(r_ap,  dtype=np.float64), (N,)).copy()
    r_in_arr  = np.broadcast_to(np.asarray(r_in,  dtype=np.float64), (N,)).copy()
    r_out_arr = np.broadcast_to(np.asarray(r_out, dtype=np.float64), (N,)).copy()

    flux_net = np.zeros(N, dtype=np.float32)
    for i in range(N):
        ap_area  = math.pi * float(r_ap_arr[i]) ** 2
        ann_area = math.pi * (float(r_out_arr[i]) ** 2 - float(r_in_arr[i]) ** 2)

        f_ap, _, _ = sep.sum_circle(plane, x[i:i+1], y[i:i+1],
                                    r=float(r_ap_arr[i]), subpix=5)
        bkg, _, _  = sep.sum_circann(plane, x[i:i+1], y[i:i+1],
                                     float(r_in_arr[i]), float(r_out_arr[i]), subpix=5)

        bkg_per_pix = float(bkg[0]) / max(ann_area, 1e-8)
        flux_net[i] = float(f_ap[0]) - bkg_per_pix * ap_area

    return flux_net


def _aperture_photometry_rgb(img_f, xs, ys, r_ap, r_in, r_out):
    """
    Per-star aperture photometry for RGB images.
    r_ap, r_in, r_out may be scalars OR arrays (one value per star).
    """
    x = np.ascontiguousarray(np.asarray(xs, dtype=np.float64))
    y = np.ascontiguousarray(np.asarray(ys, dtype=np.float64))
    img_f = np.ascontiguousarray(np.asarray(img_f, dtype=np.float32))
    N = len(x)

    r_ap_arr  = np.broadcast_to(np.asarray(r_ap,  dtype=np.float64), (N,)).copy()
    r_in_arr  = np.broadcast_to(np.asarray(r_in,  dtype=np.float64), (N,)).copy()
    r_out_arr = np.broadcast_to(np.asarray(r_out, dtype=np.float64), (N,)).copy()

    planes = [
        np.ascontiguousarray(img_f[..., 0]),
        np.ascontiguousarray(img_f[..., 1]),
        np.ascontiguousarray(img_f[..., 2]),
    ]

    flux_net = np.zeros((N, 3), dtype=np.float32)
    for i in range(N):
        ap_area  = math.pi * float(r_ap_arr[i]) ** 2
        ann_area = math.pi * (float(r_out_arr[i]) ** 2 - float(r_in_arr[i]) ** 2)

        for c, plane in enumerate(planes):
            f_ap, _, _ = sep.sum_circle(plane, x[i:i+1], y[i:i+1],
                                        r=float(r_ap_arr[i]), subpix=5)
            bkg, _, _  = sep.sum_circann(plane, x[i:i+1], y[i:i+1],
                                         float(r_in_arr[i]), float(r_out_arr[i]), subpix=5)

            bkg_per_pix = float(bkg[0]) / max(ann_area, 1e-8)
            flux_net[i, c] = float(f_ap[0]) - bkg_per_pix * ap_area

    return flux_net, None

def _crowding_fraction(matches: List[dict]) -> Tuple[float, int, int]:
    """
    Fraction of matched stars whose background annulus is contaminated by another
    catalog star. For each star we use the SAME per-star r_out the photometry uses
    as the annulus radius, and count a star as "crowded" if any OTHER matched star
    falls within that radius (i.e. sits inside its background annulus).

    Returns (fraction, n_crowded, n_total). In a globular core this runs high,
    warning the user that annulus background subtraction — and therefore the ZP —
    may be degraded by neighbor light. On a sparse field it is ~0.
    """
    n = len(matches)
    if n < 2:
        return 0.0, 0, n

    xs = np.array([float(m["src"]["x"]) for m in matches], dtype=np.float64)
    ys = np.array([float(m["src"]["y"]) for m in matches], dtype=np.float64)
    _r_ap, _r_in, r_out = _per_star_radii(matches)

    n_crowded = 0
    for i in range(n):
        dx = xs - xs[i]
        dy = ys - ys[i]
        d2 = dx * dx + dy * dy
        d2[i] = np.inf                      # exclude self
        # crowded if the nearest OTHER star sits inside this star's annulus radius
        if np.sqrt(np.min(d2)) <= r_out[i]:
            n_crowded += 1

    return (n_crowded / n), n_crowded, n

def _per_star_radii(
    matches: List[dict],
    r_ap_min: float = 2.0,
    r_ap_max: float = 15.0,
    ap_factor: float = 1.5,
    in_factor: float = 3.0,
    out_factor: float = 4.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute per-star aperture/annulus radii from SEP second-moment axes.
    fwhm_i = 2.35 * 2 * sqrt(a_i * b_i)  (geometric mean handles elliptical PSFs)
    r_ap  = ap_factor  * fwhm_i   (clamped to [r_ap_min, r_ap_max])
    r_in  = in_factor  * fwhm_i   (always > r_ap)
    r_out = out_factor * fwhm_i   (always > r_in)
    """
    N = len(matches)
    r_ap_arr  = np.empty(N, dtype=np.float64)
    r_in_arr  = np.empty(N, dtype=np.float64)
    r_out_arr = np.empty(N, dtype=np.float64)

    for i, m in enumerate(matches):
        src = m["src"]
        a = float(src["a"]) if np.isfinite(src["a"]) and src["a"] > 0 else None
        b = float(src["b"]) if np.isfinite(src["b"]) and src["b"] > 0 else None

        if a is not None and b is not None:
            fwhm = 2.35 * 2.0 * math.sqrt(a * b)
        elif a is not None:
            fwhm = 2.35 * 2.0 * a
        else:
            # fallback: use scene median from whatever the spinbox says
            fwhm = r_ap_max / ap_factor

        r_ap  = float(np.clip(ap_factor  * fwhm, r_ap_min, r_ap_max))
        r_in  = max(r_ap  + 1.0, in_factor  * fwhm)
        r_out = max(r_in  + 2.0, out_factor * fwhm)

        r_ap_arr[i]  = r_ap
        r_in_arr[i]  = r_in
        r_out_arr[i] = r_out

    return r_ap_arr, r_in_arr, r_out_arr

def _zp_star_record(matches, flux_net, magkey):
    """What the AAVSO rows need from a zero-point run besides the ZP itself:
    every matched catalog star's measured net flux, so the check star can be
    standardised through the same ZP (AAVSO's KMAG for an ENSEMBLE row), and
    how many of the comparison stars carry Gaia XP magnitudes (for NOTES)."""
    rec, n_xp, n_other = [], 0, 0
    for i, m in enumerate(matches):
        st = m.get("star") or {}
        ra, dec = _unmask_num(st.get("ra")), _unmask_num(st.get("dec"))
        if ra is None or dec is None:
            continue
        f = np.atleast_1d(np.asarray(flux_net[i], dtype=np.float64))
        rec.append((float(ra), float(dec), [float(v) for v in f]))
        if _unmask_num(st.get(magkey)) is not None:
            if st.get("gaia_source_id") is not None:
                n_xp += 1
            else:
                n_other += 1
    return {"star_flux": rec, "n_xp": n_xp, "n_other": n_other}


def _compute_zero_points_mono(matches, img_f, band="L", clip_sigma=2.5):
    xs = np.array([m["x"] for m in matches], dtype=np.float64)
    ys = np.array([m["y"] for m in matches], dtype=np.float64)

    # per-star radii (r_ap/r_in/r_out args kept as fallback scale reference only)
    r_ap_arr, r_in_arr, r_out_arr = _per_star_radii(matches)
    flux_net = _aperture_photometry_mono(img_f, xs, ys, r_ap_arr, r_in_arr, r_out_arr)

    magkey = _magkey_for_band(band)

    zps = []
    used = 0
    x, y = [], []
    for i, m in enumerate(matches):
        st = m["star"]
        f = float(flux_net[i])
        if not (f > 0):
            continue

        mag = _unmask_num(st.get(magkey))
        if mag is None:
            continue

        zps.append(float(mag) + 2.5 * math.log10(f))
        x.append(float(-2.5 * math.log10(f)))
        y.append(float(mag))
        used += 1

    zps_arr = np.asarray(zps, dtype=np.float64)
    zps, keep_mono = _sigma_clip(zps_arr, sigma=clip_sigma, return_mask=True)
    out = {
        "ZP": float(np.median(zps)) if zps.size else None,
        "n": int(zps.size),
        "std": float(np.std(zps)) if zps.size else None,
        "sem": (float(np.std(zps))/math.sqrt(int(zps.size))) if zps.size > 1 else None,
        "band": band,
        "magkey": magkey,
        "used_matches": used,
        **_zp_star_record(matches, flux_net, magkey),
        "plot": {
            "Mono": {
                "x": x, "y": y, "kept": keep_mono.tolist(),
                "zp": float(np.median(zps)) if zps.size else None,
                "title": _tr("Mono: {0} vs m_inst (y = x + ZP)").format(magkey),
            }
        }
    }
    return out

def _compute_zero_points(matches, img_f, clip_sigma=2.5):
    xs = np.array([m["x"] for m in matches], dtype=np.float64)
    ys = np.array([m["y"] for m in matches], dtype=np.float64)

    # per-star radii
    r_ap_arr, r_in_arr, r_out_arr = _per_star_radii(matches)
    flux_net, _flux_ap = _aperture_photometry_rgb(img_f, xs, ys, r_ap_arr, r_in_arr, r_out_arr)

    # Collect ZP candidates
    zp_R, zp_G, zp_B = [], [], []
    xR, yR = [], []
    xG, yG = [], []
    xB, yB = [], []

    used = 0

    for i, m in enumerate(matches):
        st = m["star"]
        fR, fG, fB = float(flux_net[i, 0]), float(flux_net[i, 1]), float(flux_net[i, 2])
        # reject non-positive net flux
        if not (fR > 0 or fG > 0 or fB > 0):
            continue
        def minst(f):
            return float(-2.5 * math.log10(f)) if f > 0 else None
        # catalog mags
        Rmag = _unmask_num(st.get("Rmag"))
        Vmag = _unmask_num(st.get("Vmag"))
        Bmag = _unmask_num(st.get("Bmag"))

        # NO flux/sec — use flux directly
        if fR > 0 and Rmag is not None:
            zp_R.append(float(Rmag) + 2.5 * math.log10(fR))
            xR.append(minst(fR)); yR.append(float(Rmag))

        if fG > 0 and Vmag is not None:
            zp_G.append(float(Vmag) + 2.5 * math.log10(fG))
            xG.append(minst(fG)); yG.append(float(Vmag))

        if fB > 0 and Bmag is not None:
            zp_B.append(float(Bmag) + 2.5 * math.log10(fB))
            xB.append(minst(fB)); yB.append(float(Bmag))

        used += 1

    zp_R_arr = np.asarray(zp_R, dtype=np.float64)
    zp_G_arr = np.asarray(zp_G, dtype=np.float64)
    zp_B_arr = np.asarray(zp_B, dtype=np.float64)
    zp_R, keep_R = _sigma_clip(zp_R_arr, sigma=clip_sigma, return_mask=True)
    zp_G, keep_G = _sigma_clip(zp_G_arr, sigma=clip_sigma, return_mask=True)
    zp_B, keep_B = _sigma_clip(zp_B_arr, sigma=clip_sigma, return_mask=True)

    def summarize(arr):
        if arr.size == 0:
            return None, 0, None, None
        med = float(np.median(arr))
        sd  = float(np.std(arr))
        n   = int(arr.size)
        sem = float(sd / math.sqrt(n)) if (n > 1 and np.isfinite(sd)) else None
        return med, n, sd, sem

    ZP_R, nR, sR, semR = summarize(zp_R)
    ZP_G, nG, sG, semG = summarize(zp_G)
    ZP_B, nB, sB, semB = summarize(zp_B)

    return {
        "ZP_R": ZP_R, "ZP_G": ZP_G, "ZP_B": ZP_B,
        "n_R": nR, "n_G": nG, "n_B": nB,
        "std_R": sR, "std_G": sG, "std_B": sB,
        "sem_R": semR, "sem_G": semG, "sem_B": semB,
        "used_matches": used,
        **_zp_star_record(matches, flux_net, "Vmag"),
        "plot": {
            "R": {"x": xR, "y": yR, "kept": keep_R.tolist(), "zp": ZP_R,
                  "title": _tr("Red channel: Rmag vs m_inst (y = x + ZP_R)")},
            "G": {"x": xG, "y": yG, "kept": keep_G.tolist(), "zp": ZP_G,
                  "title": _tr("Green channel: Vmag vs m_inst (y = x + ZP_G)")},
            "B": {"x": xB, "y": yB, "kept": keep_B.tolist(), "zp": ZP_B,
                  "title": _tr("Blue channel: Bmag vs m_inst (y = x + ZP_B)")},
        },
    }

BAND_TO_MAGKEY = {
    "L": "Vmag",
    "R": "Rmag",
    "G": "Vmag",
    "B": "Bmag",
}
def _magkey_for_band(band: str) -> str:
    b = (band or "L").strip().upper()
    return BAND_TO_MAGKEY.get(b, "Vmag")

def _rect_sum(img_f: np.ndarray, rect: QRect) -> np.ndarray:
    H, W = img_f.shape[:2]
    x0 = max(0, rect.left()); y0 = max(0, rect.top())
    x1 = min(W, rect.right() + 1); y1 = min(H, rect.bottom() + 1)
    if x1 <= x0 or y1 <= y0:
        return 0.0 if img_f.ndim == 2 else np.zeros((3,), dtype=np.float64)

    patch = img_f[y0:y1, x0:x1]
    if img_f.ndim == 2:
        return float(np.sum(patch, dtype=np.float64))
    else:
        patch = patch[..., :3]
        return patch.reshape(-1, 3).sum(axis=0).astype(np.float64)


def _rect_area_px(img_f: np.ndarray, rect: QRect) -> int:
    H, W = img_f.shape[:2]
    x0 = max(0, rect.left())
    y0 = max(0, rect.top())
    x1 = min(W, rect.right() + 1)
    y1 = min(H, rect.bottom() + 1)
    return max(0, x1 - x0) * max(0, y1 - y0)


def _mag_from_flux(flux: float, zp: Optional[float]) -> Optional[float]:
    if zp is None or not (flux > 0):
        return None
    return float(-2.5 * math.log10(flux) + float(zp))


def _mu_from_flux(flux: float, area_asec2: float, zp: Optional[float]) -> Optional[float]:
    if zp is None or not (flux > 0) or not (area_asec2 > 0):
        return None
    return float(-2.5 * math.log10(flux / area_asec2) + float(zp))

# ---------------------------- SQM/Bortle helpers ----------------------------

_BORTLE_BINS = [
    (1, 21.99, 99.0,  QT_TRANSLATE_NOOP("MagnitudeTool", "Excellent (B1)")),
    (2, 21.89, 21.99, QT_TRANSLATE_NOOP("MagnitudeTool", "Typical Dark (B2)")),
    (3, 21.69, 21.89, QT_TRANSLATE_NOOP("MagnitudeTool", "Rural (B3)")),
    (4, 20.49, 21.69, QT_TRANSLATE_NOOP("MagnitudeTool", "Rural/Suburban (B4)")),
    (5, 19.50, 20.49, QT_TRANSLATE_NOOP("MagnitudeTool", "Suburban (B5)")),
    (6, 18.94, 19.50, QT_TRANSLATE_NOOP("MagnitudeTool", "Bright Suburban (B6)")),
    (7, 18.38, 18.94, QT_TRANSLATE_NOOP("MagnitudeTool", "Suburban/Urban (B7)")),
    (8, 17.80, 18.38, QT_TRANSLATE_NOOP("MagnitudeTool", "City (B8)")),
    (9, -99.0, 17.80, QT_TRANSLATE_NOOP("MagnitudeTool", "Inner City (B9)")),
]

def _bortle_from_sqm(mu_mag_arcsec2: Optional[float]) -> Optional[dict]:
    """
    Map sky surface brightness (mag/arcsec^2) to a Bortle estimate.
    Returns dict with {bortle, label, range, mu}.
    """
    if mu_mag_arcsec2 is None:
        return None
    try:
        mu = float(mu_mag_arcsec2)
    except Exception:
        return None
    if not np.isfinite(mu):
        return None

    for bortle, lo, hi, label in _BORTLE_BINS:
        if (mu >= lo) and (mu < hi):
            return {
                "bortle": int(bortle),
                "label": str(label),
                "range": f"{lo:.2f}–{hi:.2f}" if (lo > -90 and hi < 90) else (f"≥{lo:.2f}" if hi >= 90 else f"<{hi:.2f}"),
                "mu": mu,
            }
    return None

def _header_str(header, key: str) -> str:
    try:
        if header is None:
            return ""
        v = header.get(key, "")
        return str(v).strip()
    except Exception:
        return ""

def _is_narrowband_like(header) -> bool:
    """
    Best-effort heuristic. If we can see a filter name like Ha/OIII/SII, or NB,
    we should NOT present a Bortle estimate.
    """
    if header is None:
        return False

    # Common FITS keys people have
    candidates = [
        _header_str(header, "FILTER"),
        _header_str(header, "FILTER1"),
        _header_str(header, "FILTER2"),
        _header_str(header, "FILTNAME"),
        _header_str(header, "OBJECT"),     # sometimes includes "Ha" etc (not ideal but helps)
        _header_str(header, "IMAGETYP"),
    ]
    s = " ".join([c for c in candidates if c]).upper()

    # Narrowband tokens
    nb_tokens = [
        "HA", "H-A", "Hα", "HALPHA", "H_ALPHA", "H-ALPHA",
        "OIII", "O3", "[OIII]", "O-III", "O_III",
        "SII", "S2", "[SII]", "S-II", "S_II",
        "HBETA", "H-BETA", "H_BETA",
        "NARROW", "NARROWBAND", "NB",
        "DUOBAND", "TRIBAND", "QUADBAND",
        "L-ENHANCE", "L-EXTREME", "L-ULTIMATE",
        "ALP-T", "ALPT", "ALP", "ANTLIA",  # some common LP/NB product names
    ]
    return any(tok in s for tok in nb_tokens)

class _RegionManagerDialog(QDialog):
    def __init__(self, parent, lib):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Saved Regions"))
        self.setModal(True)
        self._lib = lib
        self.selected_name = None

        v = QVBoxLayout(self)
        self._list = QListWidget(self)
        for n in lib.names():
            r = lib.get(n)
            tag = f"   [{r.kind}]" + (f"  {r.object_name}" if r.object_name else "")
            it = QListWidgetItem(f"{n}{tag}", self._list)
            it.setData(Qt.ItemDataRole.UserRole, n)
        self._list.setToolTip(self.tr(
            "Saved regions: name, shape and object. Click one and press Load, or double-click it."))
        self._list.itemDoubleClicked.connect(lambda *_: self._accept())
        v.addWidget(self._list)

        row = QHBoxLayout()
        b_load = QPushButton(self.tr("Load")); b_del = QPushButton(self.tr("Delete")); b_close = QPushButton(self.tr("Close"))
        b_load.clicked.connect(self._accept)
        b_del.clicked.connect(self._delete)
        b_close.clicked.connect(self.reject)
        row.addWidget(b_load); row.addWidget(b_del); row.addStretch(1); row.addWidget(b_close)
        v.addLayout(row)
        self.resize(440, 340)

    def _current_name(self):
        it = self._list.currentItem()
        return it.data(Qt.ItemDataRole.UserRole) if it else None

    def _accept(self):
        n = self._current_name()
        if n:
            self.selected_name = n
            self.accept()

    def _delete(self):
        n = self._current_name()
        if not n:
            return
        if QMessageBox.question(self, self.tr("Delete"), self.tr("Delete region '{0}'?").format(n),
                                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
                                ) == QMessageBox.StandardButton.Yes:
            self._lib.remove(n)
            self._list.takeItem(self._list.currentRow())

class _ResultsDialog(QDialog):
    """
    Non-blocking results window. Stays open alongside ZP graphs or other dialogs.
    """
    def __init__(self, parent, title: str, text: str):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setWindowFlag(Qt.WindowType.Window, True)
        import platform
        if platform.system() == "Darwin":
            self.setWindowFlag(Qt.WindowType.Tool, True)  
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setModal(False)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setMinimumWidth(520)

        lay = QVBoxLayout(self)

        self.lbl = QLabel(text, self)
        self.lbl.setWordWrap(True)
        self.lbl.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        from PyQt6.QtGui import QFontDatabase
        mono = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        self.lbl.setFont(mono)
        lay.addWidget(self.lbl)

        # Copy to clipboard button — useful for observatory logs
        btn_row = QHBoxLayout()
        btn_copy = QPushButton(self.tr("Copy to Clipboard"), self)
        btn_close = QPushButton(self.tr("Close"), self)
        btn_copy.clicked.connect(lambda: QApplication.clipboard().setText(text))
        btn_close.clicked.connect(self.close)
        btn_row.addWidget(btn_copy)
        btn_row.addStretch(1)
        btn_row.addWidget(btn_close)
        lay.addLayout(btn_row)

        self.adjustSize()

class ZeroPointPlotsDialog(QDialog):
    """
    Shows ZP scatter plot(s):
      x = instrumental magnitude = -2.5 log10(flux)
      y = catalog magnitude (Gaia XP synthetic, SIMBAD or APASS)
      overlay line y = x + ZP (slope fixed to 1)
    """
    def __init__(self, parent, plots: dict):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Zero Point Graphs"))
        self.resize(900, 700)

        root = QVBoxLayout(self)
        tabs = QTabWidget(self)
        root.addWidget(tabs)

        # plots: { "Mono": {...} } or { "R": {...}, "G": {...}, "B": {...} }
        for name, payload in plots.items():
            w = QWidget()
            lay = QVBoxLayout(w)

            fig = Figure(figsize=(6, 4), dpi=100)
            canvas = FigureCanvas(fig)
            ax = fig.add_subplot(111)

            x = payload.get("x", [])
            y = payload.get("y", [])
            kept = payload.get("kept", None)
            zp = payload.get("zp", None)
            title = payload.get("title", name)

            xa = np.asarray(x, dtype=float)
            ya = np.asarray(y, dtype=float)
            if kept is not None and len(kept) == len(xa):
                km = np.asarray(kept, dtype=bool)
                # rejected first so kept points draw on top
                ax.scatter(xa[~km], ya[~km], s=16, alpha=0.5, color="red",
                           label=self.tr("clipped ({0})").format(int((~km).sum())), zorder=2)
                ax.scatter(xa[km], ya[km], s=16, alpha=0.8, color="C0",
                           label=self.tr("fit ({0})").format(int(km.sum())), zorder=3)
                ax.legend(fontsize=8, loc="upper left")
            else:
                # older payloads without a mask — behave as before
                ax.scatter(xa, ya, s=16, alpha=0.8, color="C0")

            ax.set_title(title)
            ax.set_xlabel(self.tr("Instrumental magnitude  m_inst = -2.5 log10(flux)"))
            ax.set_ylabel(self.tr("Catalog magnitude  m_cat"))

            # reference line for your model
            if zp is not None and len(x) > 0:
                xmin = float(min(x)); xmax = float(max(x))
                ax.plot([xmin, xmax], [xmin + float(zp), xmax + float(zp)], linewidth=2)

            ax.grid(True, alpha=0.25)

            lay.addWidget(canvas)
            tabs.addTab(w, self.tr("Mono") if name == "Mono" else name)

        btn_close = QPushButton(self.tr("Close"), self)
        btn_close.clicked.connect(self.close)
        root.addWidget(btn_close)
        
        self.setWindowFlag(Qt.WindowType.Window, True)
        import platform
        if platform.system() == "Darwin":
            self.setWindowFlag(Qt.WindowType.Tool, True)  
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setModal(False)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)



class _AavsoBatchDialog(QDialog):
    """Review accumulated AAVSO rows, delete unwanted ones, and export a valid
    AAVSO Extended file (observer code persisted; offer to open WebObs)."""
 
    def __init__(self, parent, rows):
        super().__init__(parent)
        self.setWindowTitle(self.tr("AAVSO Submission Batch"))
        self.resize(900, 420)
        self._rows = rows           # shared list[(AavsoRow, ra, dec)] (mutated in place)
 
        v = QVBoxLayout(self)
        cols = ["NAME", "DATE (JD)", "MAG", "MERR", "FILT", "KNAME", "KMAG", "AMASS"]
        self.table = QTableWidget(0, len(cols))
        self.table.setHorizontalHeaderLabels(cols)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        # Read-only: the export writes the rows themselves, not these cells,
        # so an edit here would be silently thrown away.
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setToolTip(self.tr(
            "One row per measurement and filter. Click a row to select it; Ctrl+click or "
            "Shift+click selects several (Cmd on a Mac), then click Delete Selected."))
        v.addWidget(self.table, 1)
        self._reload()
 
        btns = QHBoxLayout()
        self.btn_del = QPushButton(self.tr("Delete Selected"))
        self.btn_del.clicked.connect(self._delete_selected)
        self.btn_clear = QPushButton(self.tr("Clear Batch"))
        self.btn_clear.clicked.connect(self._clear)
        self.btn_export = QPushButton(self.tr("Export AAVSO File…"))
        self.btn_export.setToolTip(self.tr(
            "Writes the batch as an AAVSO Extended text file. Asks for your AAVSO observer code "
            "(remembered), then offers to open the WebObs upload page."))
        self.btn_export.clicked.connect(self._export)
        self.btn_close = QPushButton(self.tr("Close"))
        self.btn_close.clicked.connect(self.accept)
        btns.addWidget(self.btn_del)
        btns.addWidget(self.btn_clear)
        btns.addStretch(1)
        btns.addWidget(self.btn_export)
        btns.addWidget(self.btn_close)
        v.addLayout(btns)
 
    def _reload(self):
        self.table.setRowCount(0)
        for (r, _ra, _dec) in self._rows:
            i = self.table.rowCount()
            self.table.insertRow(i)
            vals = [r.name, f"{r.date_jd:.5f}", f"{r.mag:.3f}",
                    ("na" if r.merr is None else f"{r.merr:.3f}"), r.filt,
                    str(r.kname), (f"{float(r.kmag):.3f}" if _num(r.kmag) else str(r.kmag)),
                    ("na" if r.amass is None else f"{r.amass:.3f}")]
            for j, val in enumerate(vals):
                self.table.setItem(i, j, QTableWidgetItem(val))
 
    def _delete_selected(self):
        idx = sorted({m.row() for m in self.table.selectedIndexes()}, reverse=True)
        for i in idx:
            if 0 <= i < len(self._rows):
                del self._rows[i]
        self._reload()
 
    def _clear(self):
        self._rows.clear()
        self._reload()
 
    def _export(self):
        if not self._rows:
            QMessageBox.information(self, self.tr("Export"), self.tr(
                "The batch is empty. Close this window, measure a star, then click "
                "Add Measurement → AAVSO Batch."))
            return
        names = {r.name for (r, _ra, _dec) in self._rows}
        if len(names) > 1:
            QMessageBox.warning(
                self, self.tr("Multiple Targets"),
                self.tr("This batch mixes STARIDs: {0}"
                        ".\nAAVSO Extended files are per-target. Export one target at a time "
                        "(delete the others first).").format(", ".join(sorted(names))))
            return
 
        settings = QSettings()
        prev = settings.value("AAVSO/observer_code", "", type=str)
        code, ok = QInputDialog.getText(self, self.tr("Observer Code"),
                                        self.tr("AAVSO observer code:"), text=prev)
        if not ok or not code.strip():
            return
        code = code.strip().upper()
        settings.setValue("AAVSO/observer_code", code)
 
        _r0, ra, dec = self._rows[0]
        rows_only = [r for (r, _ra, _dec) in self._rows]
        try:
            text = aav.format_aavso_extended(rows_only, obscode=code, ra_deg=ra, dec_deg=dec)
        except Exception as e:
            QMessageBox.critical(self, self.tr("Export"), self.tr("Could not format file:\n{0}").format(e))
            return
 
        path, _ = QFileDialog.getSaveFileName(self, self.tr("Save AAVSO File"), "",
                                              "Text files (*.txt *.dat *.csv)")
        if not path:
            return
        try:
            with open(path, "w") as f:
                f.write(text)
        except Exception as e:
            QMessageBox.critical(self, self.tr("Export"), self.tr("Failed to write file:\n{0}").format(e))
            return
 
        msg = QMessageBox(self)
        msg.setWindowTitle(self.tr("Export AAVSO"))
        msg.setText(self.tr("Wrote {0} row(s) →\n{1}\n\nOpen the AAVSO WebObs upload page now?").format(len(rows_only), path))
        yes = msg.addButton(self.tr("Open WebObs"), QMessageBox.ButtonRole.AcceptRole)
        msg.addButton(self.tr("Close"), QMessageBox.ButtonRole.RejectRole)
        msg.exec()
        if msg.clickedButton() == yes:
            webbrowser.open("https://apps.aavso.org/v2/data/submit/photometry/")
 
 
def _num(x):
    try:
        float(x); return True
    except (TypeError, ValueError):
        return False


# ---------------------------- UI dialog (initial) ----------------------------
class MagnitudeRegionDialog(QDialog):
    """
    Pick ONE target (box, ellipse, freehand outline, or a star with a fitted
    aperture). The background box is placed automatically (auto_rect_box).
    Measure sends the target to the Magnitude window and measures it there in
    one go; Use Target only sends it. The preview can be stretched to see dim
    regions on linear data.

    The Magnitude window owns the active-view connection and forwards view
    changes here (_on_active_doc_changed), so this picker follows the active
    image without a connection of its own to clean up.
    """
    # Mode keys (item data of mode_combo); the labels are translated.
    MODES = ("Star (auto)", "Box", "Ellipse", "Freehand")

    def __init__(self, parent, doc_manager, icon=None):
        super().__init__(parent)
        self._main = parent
        self.doc_manager = doc_manager
        self.doc = self.doc_manager.get_active_document()
        self._path = QPainterPath()
        self._path_item: QGraphicsPathItem | None = None
        self._ellipse_item: QGraphicsEllipseItem | None = None
        self._pen_live = QPen(QColor(0, 255, 0), 3, Qt.PenStyle.DashLine)
        self._pen_live.setCosmetic(True)
        self._pen_final = QPen(QColor(255, 0, 0), 3)
        self._pen_final.setCosmetic(True)
        if icon:
            try: self.setWindowIcon(icon)
            except Exception: pass

        self.setWindowTitle(self.tr("Magnitude Tool — Select Target Region"))
        self.setWindowFlag(Qt.WindowType.Window, True)
        import platform
        if platform.system() == "Darwin":
            self.setWindowFlag(Qt.WindowType.Tool, True)  
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setModal(False)
        self.resize(900, 600)

        self.auto_stretch = True
        self.zoom_factor = 1.0
        self._user_zoomed = False

        self.target_rect_scene = QRectF()
        self.target_item: QGraphicsRectItem | None = None
        self.bg_item: QGraphicsRectItem | None = None
        self._auto_ellipse_item = None
        self._auto_mask = None
        self._auto_verts = None
        self._drawing = False
        self._origin_scene = QPointF()

        # --- scene/view ---
        self.scene = QGraphicsScene(self)
        self.view = QGraphicsView(self)
        self.view.setScene(self.scene)
        self.view.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)

        self.view.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.view.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self._zoom_debounce_ms = 70
        self._interactive_timer = QTimer(self)
        self._interactive_timer.setSingleShot(True)
        self._interactive_timer.timeout.connect(self._end_interactive_present)

        self._interactive_active = False

        # Make interactive updates cheaper (optional but helps a lot)
        self.view.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.MinimalViewportUpdate)
        self.view.setOptimizationFlag(QGraphicsView.OptimizationFlag.DontSavePainterState, True)
        self.view.setOptimizationFlag(QGraphicsView.OptimizationFlag.DontAdjustForAntialiasing, True)
        # --- layout ---
        v = QVBoxLayout(self)
        self.lbl = QLabel(self._outline_hint())

        self.lbl.setWordWrap(True)
        v.addWidget(self.lbl)

        self.mode_combo = QComboBox()
        for key, label in (("Box", self.tr("Box")), ("Ellipse", self.tr("Ellipse")),
                           ("Freehand", self.tr("Freehand")),
                           ("Star (auto)", self.tr("Star (auto)"))):
            self.mode_combo.addItem(label, key)
        self.mode_combo.setToolTip(self.tr(
            "Box and Ellipse: drag from corner to corner. Freehand: trace round the object; it "
            "closes when you let go. Star (auto): click a star and an aperture is fitted to it. "
            "Changing this clears the outline."))
        v.insertWidget(1, self.mode_combo)  # under label, above view

        # Auto-star controls (only meaningful in 'Star (auto)' mode)
        self._auto_ctl = QWidget()
        _ar = QHBoxLayout(self._auto_ctl); _ar.setContentsMargins(0, 0, 0, 0)
        lbl_capture = QLabel(self.tr("Capture:"))
        _ar.addWidget(lbl_capture)
        self.spin_capture = QDoubleSpinBox()
        self.spin_capture.setRange(90.0, 99.9)
        self.spin_capture.setSingleStep(0.5)
        self.spin_capture.setDecimals(1)
        self.spin_capture.setValue(99.0)
        self.spin_capture.setSuffix(" %")
        self.spin_capture.setToolTip(self.tr(
            "Fraction of the star's total flux the aperture should enclose.\n"
            "The half-flux radius (HFR) alone captures only ~50%; this scales the\n"
            "ellipse out along the measured curve-of-growth so the magnitude\n"
            "reflects (nearly) the full integrated flux."))
        lbl_capture.setToolTip(self.spin_capture.toolTip())
        _ar.addWidget(self.spin_capture)
        self.chk_circular = QCheckBox(self.tr("Circular"))
        self.chk_circular.setToolTip(self.tr("Ignore the measured eccentricity and use a circular aperture."))
        _ar.addWidget(self.chk_circular)
        _ar.addStretch(1)
        v.insertWidget(2, self._auto_ctl)
        self._auto_ctl.setVisible(False)

        v.addWidget(self.view, 1)

        btn_row = QHBoxLayout()
        self.btn_measure = QPushButton(self.tr("Measure"))
        self.btn_measure.setToolTip(self.tr(
            "Sends the target and the gold background box to the Magnitude / Surface Brightness "
            "window, closes this picker and measures it: catalog stars, zero points and the "
            "result in one go."))
        self.btn_measure.setStyleSheet(_primary_button_sheet())
        self.btn_apply = QPushButton(self.tr("Use Target"))
        self.btn_apply.setToolTip(self.tr(
            "Sends the outlined target and the gold background box to the Magnitude / Surface "
            "Brightness window and closes this picker, without measuring (to save it as a "
            "region, for example)."))
        self.btn_cancel = QPushButton(self.tr("Cancel"))
        self.btn_find_bg = QPushButton(self.tr("Find Background"))
        self.btn_find_bg.setToolTip(self.tr(
            "Places the gold background box again: an automatic search for the darkest patch at "
            "least 100 pixels from the edges. Its size is Auto background box (px) in the main window."))
        self.btn_toggle = QPushButton(self.tr("Disable Auto-Stretch") if self.auto_stretch else self.tr("Enable Auto-Stretch"))
        self.btn_toggle.setToolTip(self.tr(
            "Brightens this preview so faint structure on linear data is visible. "
            "Display only: the measurement always uses the unstretched pixels."))

        btn_row.addWidget(self.btn_toggle)
        btn_row.addWidget(self.btn_find_bg)
        btn_row.addStretch(1)
        btn_row.addWidget(self.btn_cancel)
        btn_row.addWidget(self.btn_apply)
        btn_row.addWidget(self.btn_measure)
        v.addLayout(btn_row)

        from setiastro.saspro.widgets.themed_buttons import themed_toolbtn

        zoom_row = QHBoxLayout()
        self.btn_zoom_out = themed_toolbtn("zoom-out", self.tr("Zoom out (or roll the mouse wheel down over the image)"))
        self.btn_zoom_in  = themed_toolbtn("zoom-in", self.tr("Zoom in (or roll the mouse wheel up over the image)"))
        self.btn_zoom_100 = themed_toolbtn("zoom-original", self.tr("Zoom to 100%: one image pixel per screen pixel"))
        self.btn_zoom_fit = themed_toolbtn("zoom-fit-best", self.tr("Fit the whole image in the window"))

        zoom_row.addWidget(self.btn_zoom_out)
        zoom_row.addWidget(self.btn_zoom_in)
        zoom_row.addWidget(self.btn_zoom_100)
        zoom_row.addWidget(self.btn_zoom_fit)
        zoom_row.addStretch(1)
        v.addLayout(zoom_row)


        # wiring
        self.btn_cancel.clicked.connect(self.close)
        self.btn_toggle.clicked.connect(self._toggle_autostretch)
        self.btn_find_bg.clicked.connect(self._on_find_background)
        self.btn_zoom_in.clicked.connect(lambda: self._zoom(1.25))
        self.btn_zoom_out.clicked.connect(lambda: self._zoom(0.8))
        self.btn_zoom_100.clicked.connect(self.zoom_100)
        self.btn_zoom_fit.clicked.connect(self.fit_to_view)
        self.btn_apply.clicked.connect(lambda: self._on_use_target())
        self.btn_measure.clicked.connect(self._on_measure)

        # mouse events
        self.view.viewport().installEventFilter(self)

        # Following the active image: the Magnitude window forwards
        # currentDocumentChanged to _on_active_doc_changed. (This used to
        # connect to the parent's currentDocumentChanged, but the parent is the
        # Magnitude window, which has no such signal, so it never followed.)

        self._pixmap_item = None
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        self._load_image()
        QTimer.singleShot(0, self.fit_to_view)

    # ---------- doc helpers ----------
    def _begin_interactive_present(self):
        """
        Switch to FAST transform while user is actively zooming/panning.
        """
        if self._interactive_active:
            # restart debounce
            self._interactive_timer.start(self._zoom_debounce_ms)
            return

        self._interactive_active = True

        # FAST path: disable smooth pixmap transform
        try:
            self.view.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        except Exception:
            pass

        # keep debounce running
        self._interactive_timer.start(self._zoom_debounce_ms)

    def _end_interactive_present(self):
        """
        Restore SMOOTH transform after interaction stops, then repaint once.
        """
        self._interactive_active = False
        try:
            self.view.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        except Exception:
            pass

        # Force a final high-quality redraw
        try:
            self.view.viewport().update()
        except Exception:
            pass


    def _active_doc(self):
        d = self.doc_manager.get_active_document()
        return d if d is not None else self.doc

    def _doc_image_float01(self) -> np.ndarray:
        doc = self._active_doc()
        img = getattr(doc, "image", None)
        no_image = self.tr(
            "Open an image first (File > Open, or drag a file onto SASpro), then click its "
            "window so it is the active image.")
        if img is None:
            raise ValueError(no_image)

        img = np.asarray(img)
        if img.size == 0:
            raise ValueError(no_image)

        # normalize integers → [0,1]
        if img.dtype.kind in "ui":
            mx = float(np.iinfo(img.dtype).max)
            img = img.astype(np.float32) / (mx if mx > 0 else 1.0)
        else:
            img = img.astype(np.float32, copy=False)

        # ---- allow mono for ROI picking (convert to RGB for DISPLAY only) ----
        if img.ndim == 2:
            return np.dstack([img, img, img]).astype(np.float32, copy=False)

        if img.ndim == 3:
            if img.shape[2] == 1:
                m = img[..., 0]
                return np.dstack([m, m, m]).astype(np.float32, copy=False)
            if img.shape[2] >= 3:
                return img[..., :3].astype(np.float32, copy=False)

        raise ValueError(f"Unsupported image shape for ROI picker: {img.shape}")

    def _capture_view_state(self):
        """
        Capture current view transform + center point in scene coords.
        """
        try:
            t = self.view.transform()
            center_scene = self.view.mapToScene(self.view.viewport().rect().center())
            return (t, center_scene)
        except Exception:
            return None

    def _restore_view_state(self, state):
        """
        Restore transform + center point.
        """
        if not state:
            return
        try:
            t, center_scene = state
            self.view.setTransform(t)
            self.view.centerOn(center_scene)
        except Exception:
            pass

    def _mode(self) -> str:
        """The picking mode's key ("Box", "Ellipse", "Freehand", "Star (auto)"),
        never the translated label."""
        key = self.mode_combo.currentData()
        return key if key else self.mode_combo.currentText()

    def set_mode(self, key: str):
        """Switch to a mode by key. A change clears the current outline."""
        i = self.mode_combo.findData(key)
        if i >= 0 and i != self.mode_combo.currentIndex():
            self.mode_combo.setCurrentIndex(i)

    def _outline_hint(self) -> str:
        return self.tr(
            "Hold the left mouse button and drag over the object on the image to outline it (no "
            "modifier key); pick Box, Ellipse or Freehand in the list below, or Star (auto) to "
            "click one star. The gold box is the background, placed automatically. Mouse wheel "
            "zooms. Click Measure when done.")

    def _on_mode_changed(self, _idx):
        # Changing mode clears any existing selection so it's always exactly
        # one region.
        self._clear_target_items()
        mode = self._mode()
        is_auto = (mode == "Star (auto)")
        if hasattr(self, "_auto_ctl"):
            self._auto_ctl.setVisible(is_auto)
        if is_auto:
            self.lbl.setText(self.tr(
                "Click once on the star's core with the left mouse button (no modifier key); an "
                "aperture ellipse is fitted to it. Capture sets how much of the star's light it "
                "encloses: change it, then click the star again. The gold box is the background, "
                "placed automatically. Click Measure when done."))
        else:
            self.lbl.setText(self._outline_hint())

    def _display_rgb01(self, img_rgb01: np.ndarray) -> np.ndarray:
        # preview-only stretch
        if not self.auto_stretch:
            return np.clip(img_rgb01, 0.0, 1.0).astype(np.float32, copy=False)

        # Use SASpro canonical stretch for preview (non-destructive; does NOT affect photometry)
        try:
            disp = stretch_color_image(
                img_rgb01,
                target_median=0.35,
                linked=True,          # better visibility for NB/odd color balance data
                normalize=False,       # keep the look stable; you can flip to True if you want punchier preview
                apply_curves=False,    # keep it “honest” and fast
                curves_boost=0.0,
                blackpoint_sigma=3.5,  # roughly similar vibe to your old "sigma=2"
                no_black_clip=False,
                hdr_compress=False,
                hdr_amount=0.0,
                hdr_knee=0.75,
                luma_only=False,
                high_range=False,
            )
            return np.clip(disp, 0.0, 1.0).astype(np.float32, copy=False)
        except Exception:
            # worst case: just show clipped linear
            return np.clip(img_rgb01, 0.0, 1.0).astype(np.float32, copy=False)


    # ---------- render ----------
    def _load_image(self, preserve_view_state=None, keep_overlays=True):
        try:
            img = self._doc_image_float01()
        except Exception as e:
            QMessageBox.warning(self, self.tr("No Image"), str(e))
            self.close()
            return

        disp = self._display_rgb01(img)
        h, w, _ = disp.shape

        self._disp_buf8 = np.ascontiguousarray((np.clip(disp, 0, 1) * 255).astype(np.uint8))
        qimg = QImage(self._disp_buf8.data, w, h, self._disp_buf8.strides[0], QImage.Format.Format_RGB888)
        pix = QPixmap.fromImage(qimg)

        if self._pixmap_item is None or (not keep_overlays):
            self.scene.clear()
            self._pixmap_item = self.scene.addPixmap(pix)
            self._pixmap_item.setPos(0, 0)
        else:
            self._pixmap_item.setPixmap(pix)
            self._pixmap_item.setPos(0, 0)

        self.scene.setSceneRect(0, 0, pix.width(), pix.height())

        if preserve_view_state is not None:
            self._restore_view_state(preserve_view_state)
        else:
            self.view.resetTransform()
            self.view.fitInView(self._pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)
            self._user_zoomed = False
        seed = getattr(self.parent(), "_pending_seed_xy", None)
        if seed is not None:
            try:
                self.parent()._pending_seed_xy = None
                self.set_mode("Star (auto)")
                self._auto_pick_star(QPointF(float(seed[0]), float(seed[1])))
                # center the view on the star
                self.view.centerOn(float(seed[0]), float(seed[1]))
            except Exception:
                pass

        # If you're keeping overlays, DON'T blow away bg/target here.
        # Only auto-find bg if bg doesn't exist.
        if self.bg_item is None:
            self._on_find_background()


    def _toggle_autostretch(self):
        view_state = self._capture_view_state() if self._user_zoomed else None

        self.auto_stretch = not self.auto_stretch
        self.btn_toggle.setText(self.tr("Disable Auto-Stretch") if self.auto_stretch else self.tr("Enable Auto-Stretch"))

        # reload image but keep zoom/pan if user zoomed
        self._load_image(preserve_view_state=view_state, keep_overlays=True)

    def _zoom(self, factor: float):
        self._user_zoomed = True

        # start FAST interactive mode
        self._begin_interactive_present()

        cur = self.view.transform().m11()
        new_scale = cur * factor
        if new_scale < 0.01 or new_scale > 100.0:
            return

        self.view.scale(factor, factor)

    def zoom_100(self):
        self._user_zoomed = True
        self.view.resetTransform()
        self.view.scale(1.0, 1.0)


    def fit_to_view(self):
        self._user_zoomed = False
        self.view.resetTransform()
        if self._pixmap_item is not None:
            self.view.fitInView(self._pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)

    def showEvent(self, e):
        super().showEvent(e)
        QTimer.singleShot(0, self.fit_to_view)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if not self._user_zoomed:
            self.fit_to_view()

    # ---------- background auto-box ----------
    def _on_find_background(self):
        try:
            img = self._doc_image_float01()

            # Pull desired box size from the parent tool if available
            box = 50
            p = self.parent()
            if p is not None and hasattr(p, "bg_box_size"):
                try:
                    box = int(p.bg_box_size.value())
                except Exception:
                    box = 50

            x, y, w, h = auto_rect_box(img, box=box, margin=100)
            # (or auto_rect_50x50(img) if you want fixed behavior)
        except Exception as e:
            QMessageBox.warning(self, self.tr("Background"), str(e))
            return

        if self.bg_item:
            try:
                self.scene.removeItem(self.bg_item)
            except Exception:
                pass

        pen = QPen(QColor(255, 215, 0), 3)  # gold
        pen.setCosmetic(True)
        rect_scene = QRectF(float(x), float(y), float(w), float(h))
        self.bg_item = self.scene.addRect(rect_scene, pen)


    def _target_mask(self) -> Optional[np.ndarray]:
        if self._pixmap_item is None:
            return None
        bounds = self._pixmap_item.boundingRect()
        W = int(bounds.width())
        H = int(bounds.height())
        if W <= 0 or H <= 0:
            return None

        mode = self._mode()

        if mode == "Star (auto)":
            return self._auto_mask

        # start with empty mask
        mask_img = QImage(W, H, QImage.Format.Format_Grayscale8)
        mask_img.fill(0)

        p = QPainter(mask_img)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(255, 255, 255))

        if mode == "Box" and not self.target_rect_scene.isNull():
            p.drawRect(self.target_rect_scene.toRect())
        elif mode == "Ellipse" and not self.target_rect_scene.isNull():
            p.drawEllipse(self.target_rect_scene)
        elif mode == "Freehand" and not self._path.isEmpty():
            p.drawPath(self._path)

        p.end()

        ptr = mask_img.bits()
        ptr.setsize(mask_img.bytesPerLine() * H)
        arr = np.frombuffer(ptr, dtype=np.uint8).reshape(H, mask_img.bytesPerLine())
        arr = arr[:, :W]
        return (arr > 0)


    # ---------- target drawing ----------
    def _clear_target_items(self):
        for it in (self.target_item, self._ellipse_item, self._path_item,
                   getattr(self, "_auto_ellipse_item", None)):
            if it is not None:
                try: self.scene.removeItem(it)
                except Exception: pass
        self.target_item = None
        self._ellipse_item = None
        self._path_item = None
        self._auto_ellipse_item = None
        self._auto_mask = None
        self._auto_verts = None
        self.target_rect_scene = QRectF()
        self._path = QPainterPath()

    def eventFilter(self, source, event):
        if source is self.view.viewport():
            et = event.type()

            if et == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                mode = self._mode()
                if mode == "Star (auto)":
                    self._auto_pick_star(self.view.mapToScene(event.pos()))
                    return True
                self._drawing = True
                self._origin_scene = self.view.mapToScene(event.pos())

                self._clear_target_items()

                if mode == "Freehand":
                    self._path = QPainterPath(self._origin_scene)
                    self._path_item = self.scene.addPath(self._path, self._pen_live)

                return True

            elif et == QEvent.Type.MouseMove and self._drawing:
                cur = self.view.mapToScene(event.pos())
                mode = self._mode()

                if mode == "Box":
                    self.target_rect_scene = QRectF(self._origin_scene, cur).normalized()
                    if self.target_item is None:
                        self.target_item = self.scene.addRect(self.target_rect_scene, self._pen_live)
                    else:
                        self.target_item.setRect(self.target_rect_scene)

                elif mode == "Ellipse":
                    self.target_rect_scene = QRectF(self._origin_scene, cur).normalized()
                    if self._ellipse_item is None:
                        self._ellipse_item = self.scene.addEllipse(self.target_rect_scene, self._pen_live)
                    else:
                        self._ellipse_item.setRect(self.target_rect_scene)

                else:  # Freehand
                    self._path.lineTo(cur)
                    if self._path_item is not None:
                        self._path_item.setPath(self._path)

                return True

            elif et == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton and self._drawing:
                self._drawing = False
                cur = self.view.mapToScene(event.pos())
                mode = self._mode()

                if mode in ("Box", "Ellipse"):
                    self.target_rect_scene = QRectF(self._origin_scene, cur).normalized()
                    if self.target_rect_scene.width() < 10 or self.target_rect_scene.height() < 10:
                        self._clear_target_items()
                        point_at(self.view, self.tr(
                            "That outline is too small. Drag a larger shape, at least 10 image "
                            "pixels wide and high."))
                        return True

                    # finalize pen
                    if mode == "Box" and self.target_item is not None:
                        self.target_item.setPen(self._pen_final)
                    if mode == "Ellipse" and self._ellipse_item is not None:
                        self._ellipse_item.setPen(self._pen_final)

                else:  # Freehand
                    # close path and finalize
                    if self._path.elementCount() < 10:
                        self._clear_target_items()
                        point_at(self.view, self.tr(
                            "That outline is too short. Keep the left mouse button held and "
                            "trace all the way round the object before letting go."))
                        return True
                    self._path.closeSubpath()
                    if self._path_item is not None:
                        self._path_item.setPen(self._pen_final)
                        self._path_item.setPath(self._path)

                return True

            elif et == QEvent.Type.Wheel:
                self._begin_interactive_present()
                angle = event.angleDelta().y()
                if angle == 0:
                    return True
                self._zoom(1.25 if angle > 0 else 0.8)
                return True

        return super().eventFilter(source, event)


    def _scene_rect_to_qrect(self, r: QRectF) -> QRect:
        if r is None or r.isNull():
            return QRect()
        bounds = self._pixmap_item.boundingRect() if self._pixmap_item else QRectF()
        W = int(bounds.width()); H = int(bounds.height())
        x = int(max(0.0, min(bounds.width(),  r.left())))
        y = int(max(0.0, min(bounds.height(), r.top())))
        w = int(max(1.0, min(bounds.width()  - x, r.width())))
        h = int(max(1.0, min(bounds.height() - y, r.height())))
        return QRect(x, y, w, h)

    def _current_geometry_px(self):
        mode = self._mode()
        if mode == "Star (auto)":
            if self._auto_verts is not None and len(self._auto_verts) >= 3:
                return {"kind": "ellipse", "verts_px": np.asarray(self._auto_verts, dtype=np.float64)}
            return None
        if mode == "Box" and not self.target_rect_scene.isNull():
            r = self.target_rect_scene
            corners = [(r.left(), r.top()), (r.right(), r.top()),
                       (r.right(), r.bottom()), (r.left(), r.bottom())]
            return {"kind": "box", "verts_px": mreg.densify_polygon(corners, per_edge=16)}
        if mode == "Ellipse" and not self.target_rect_scene.isNull():
            r = self.target_rect_scene
            cx, cy = r.center().x(), r.center().y()
            ax, ay = r.width() / 2.0, r.height() / 2.0
            th = np.linspace(0.0, 2.0 * np.pi, 160, endpoint=False)
            verts = np.column_stack([cx + ax * np.cos(th), cy + ay * np.sin(th)])
            return {"kind": "ellipse", "verts_px": verts}
        if mode == "Freehand" and not self._path.isEmpty():
            verts = []
            for poly in self._path.toSubpathPolygons():
                for i in range(poly.count()):
                    p = poly.at(i)
                    verts.append((p.x(), p.y()))
            if len(verts) >= 3:
                return {"kind": "freehand", "verts_px": np.asarray(verts, dtype=np.float64)}
        return None

    # ---------- auto star detection ----------
    def _auto_gray_linear(self) -> np.ndarray:
        """Single linear grayscale plane for SEP (mean of channels)."""
        img = self._doc_image_float01()
        gray = img.mean(axis=2) if img.ndim == 3 else img
        return np.ascontiguousarray(gray, dtype=np.float32)

    def _flux_radius_one(self, data_sub, x, y, rmax, frac):
        """Radius enclosing `frac` of the flux within rmax, via SEP curve-of-growth."""
        try:
            r, _flag = sep.flux_radius(
                np.ascontiguousarray(data_sub, dtype=np.float32),
                np.array([float(x)]), np.array([float(y)]),
                np.array([float(rmax)]), [float(frac)], subpix=5)
            rv = float(np.atleast_1d(r).ravel()[0])
            if np.isfinite(rv) and rv > 0:
                return rv
        except Exception:
            pass
        return None

    def _rotated_ellipse_mask(self, H, W, cx, cy, A, B, theta) -> np.ndarray:
        A = max(float(A), 0.5); B = max(float(B), 0.5)
        R = int(math.ceil(max(A, B))) + 2
        x0 = max(0, int(math.floor(cx - R))); x1 = min(W, int(math.ceil(cx + R)) + 1)
        y0 = max(0, int(math.floor(cy - R))); y1 = min(H, int(math.ceil(cy + R)) + 1)
        mask = np.zeros((H, W), dtype=bool)
        if x1 <= x0 or y1 <= y0:
            return mask
        ys, xs = np.mgrid[y0:y1, x0:x1]
        dx = xs.astype(np.float64) - cx
        dy = ys.astype(np.float64) - cy
        ct = math.cos(theta); st = math.sin(theta)
        xr =  dx * ct + dy * st
        yr = -dx * st + dy * ct
        mask[y0:y1, x0:x1] = (xr / A) ** 2 + (yr / B) ** 2 <= 1.0
        return mask

    def _rotated_ellipse_verts(self, cx, cy, A, B, theta, n=160) -> np.ndarray:
        t = np.linspace(0.0, 2.0 * np.pi, int(n), endpoint=False)
        ex = A * np.cos(t); ey = B * np.sin(t)
        ct = math.cos(theta); st = math.sin(theta)
        vx = cx + ex * ct - ey * st
        vy = cy + ex * st + ey * ct
        return np.column_stack([vx, vy]).astype(np.float64)

    def _auto_detect_star_at(self, gray, cx, cy, capfrac, circular):
        """Detect the star nearest (cx, cy) and return an aperture ellipse enclosing
        ~capfrac of its flux: (Cx, Cy, A, B, theta, hfr, ecc, r_cap) in full-image
        px, or None."""
        H, W = gray.shape[:2]
        win = 64
        x0 = int(max(0, math.floor(cx) - win)); x1 = int(min(W, math.floor(cx) + win + 1))
        y0 = int(max(0, math.floor(cy) - win)); y1 = int(min(H, math.floor(cy) + win + 1))
        cut = np.ascontiguousarray(gray[y0:y1, x0:x1], dtype=np.float32)
        if cut.size < 25:
            return None

        try:
            bkg = sep.Background(cut)
            data_sub = cut - bkg.back()
            err = float(bkg.globalrms)
        except Exception:
            med = float(np.median(cut))
            data_sub = cut - med
            err = float(np.std(cut))
        if not (err > 0):
            err = float(np.std(data_sub)) or 1e-6

        sources = None
        for thr in (5.0, 3.0, 2.0):
            try:
                _seed_sep_rng()      # the same click always fits the same aperture
                s = sep.extract(data_sub, float(thr), err=err)
            except Exception:
                s = None
            if s is not None and len(s) > 0:
                sources = s
                break
        if sources is None or len(sources) == 0:
            return None

        lx = cx - x0; ly = cy - y0
        sxx = np.asarray(sources["x"], dtype=np.float64)
        syy = np.asarray(sources["y"], dtype=np.float64)
        j = int(np.argmin((sxx - lx) ** 2 + (syy - ly) ** 2))
        if math.hypot(sxx[j] - lx, syy[j] - ly) > win:
            return None

        sx = float(sxx[j]); sy = float(syy[j])
        a = max(float(sources["a"][j]), 0.5)
        b = max(min(float(sources["b"][j]), a), 0.3)
        theta = float(sources["theta"][j])
        ecc = float(math.sqrt(max(0.0, 1.0 - (b * b) / (a * a))))

        rmax_hfr = float(min(win - 1, max(6.0 * a, 12.0)))
        hfr = self._flux_radius_one(data_sub, sx, sy, rmax_hfr, 0.5)
        if hfr is None or not (hfr > 0):
            hfr = 1.1774 * (2.0 * a)   # HWHM of a Gaussian with sigma~=a

        rmax_cap = float(min(win - 1, max(4.0 * hfr, 8.0)))
        r_cap = self._flux_radius_one(data_sub, sx, sy, rmax_cap, capfrac)
        if r_cap is None or not (r_cap > hfr):
            # Gaussian-equivalent scaling from HFR (fallback when wings are missing)
            f = min(max(capfrac, 0.5), 0.9999)
            r_cap = hfr * math.sqrt(math.log(1.0 - f) / math.log(0.5))
        r_cap = float(min(r_cap, win - 1))

        Cx = x0 + sx; Cy = y0 + sy
        if circular:
            A = B = r_cap
        else:
            q = max(1e-3, b / a)          # minor/major axis ratio
            A = r_cap / math.sqrt(q)      # area-preserving: A*B = r_cap^2, A/B = a/b
            B = r_cap * math.sqrt(q)
        return (Cx, Cy, A, B, theta, float(hfr), ecc, float(r_cap))

    def _auto_pick_star(self, scene_pt):
        try:
            gray = self._auto_gray_linear()
        except Exception as e:
            QMessageBox.warning(self, self.tr("Auto Star"), str(e))
            return
        H, W = gray.shape[:2]
        cx = float(np.clip(scene_pt.x(), 0, W - 1))
        cy = float(np.clip(scene_pt.y(), 0, H - 1))
        capfrac = float(self.spin_capture.value()) / 100.0
        circular = self.chk_circular.isChecked()

        try:
            res = self._auto_detect_star_at(gray, cx, cy, capfrac, circular)
        except Exception as e:
            QMessageBox.warning(self, self.tr("Auto Star"), self.tr("Detection failed:\n{0}").format(e))
            return
        if res is None:
            point_at(self.view, self.tr(
                "No star found near that click. Click right on the star's core; roll the mouse "
                "wheel over the image to zoom in and aim."))
            return

        Cx, Cy, A, B, theta, hfr, ecc, r_cap = res
        mask = self._rotated_ellipse_mask(H, W, Cx, Cy, A, B, theta)
        if int(mask.sum()) < 9:
            point_at(self.spin_capture, self.tr(
                "The fitted aperture is under 9 pixels. Raise Capture and click the star again, "
                "or click a brighter star."))
            return
        verts = self._rotated_ellipse_verts(Cx, Cy, A, B, theta, n=160)

        self._clear_target_items()
        self._auto_mask = mask
        self._auto_verts = verts
        poly = QPolygonF([QPointF(float(px), float(py)) for px, py in verts])
        path = QPainterPath(); path.addPolygon(poly); path.closeSubpath()
        self._auto_ellipse_item = self.scene.addPath(path, self._pen_final)

        self.lbl.setText(self.tr(
            "Auto star @ ({0:.1f}, {1:.1f}) - HFR {2:.2f}px, ecc {3:.2f}, "
            "aperture r~={4:.1f}px (~{5:.1f}% flux, {6} px). "
            "Re-click or adjust Capture% if needed, then click Measure.").format(
            Cx, Cy, hfr, ecc, r_cap, capfrac * 100, int(mask.sum())))

    def _on_use_target(self) -> bool:
        """Send the target and the background box to the Magnitude window and
        close. Returns False (and shows what to do) when there is no target."""
        mask = self._target_mask()
        if mask is None or int(mask.sum()) < 25:
            if self._mode() == "Star (auto)":
                hint = self.tr("Click the star's core on this image first, then click Measure.")
            else:
                hint = self.tr(
                    "Draw the target first: hold the left mouse button and drag over the object on "
                    "this image, then click Measure.")
            point_at(self.view, hint)
            return False

        # background is whatever is drawn (gold); if missing, recompute
        if self.bg_item is None:
            self._on_find_background()

        bgq = QRect()
        if self.bg_item is not None:
            bgq = self._scene_rect_to_qrect(self.bg_item.rect())

        # compute a bbox for info text (optional, but useful)
        try:
            ys, xs = np.nonzero(mask)
            if xs.size > 0 and ys.size > 0:
                x0, x1 = int(xs.min()), int(xs.max())
                y0, y1 = int(ys.min()), int(ys.max())
                bbox = QRect(x0, y0, (x1 - x0 + 1), (y1 - y0 + 1))
            else:
                bbox = QRect()
        except Exception:
            bbox = QRect()

        # push to parent MagnitudeToolDialog if it has setters
        parent = self.parent()
        if parent is not None:
            if hasattr(parent, "set_object_mask"):
                parent.set_object_mask(mask, geometry=self._current_geometry_px())

            # (optional but recommended) also pass bg as mask if you add the setter
            if hasattr(parent, "set_background_rect"):
                parent.set_background_rect(bgq)

            # convenience: update label if present
            if hasattr(parent, "lbl_info"):
                parent.lbl_info.setText(
                    self.tr("Target set: {0} px").format(int(mask.sum()))
                    + (f"  (bbox x={bbox.x()}, y={bbox.y()}, w={bbox.width()}, h={bbox.height()})" if not bbox.isNull() else "")
                    + "\n"
                    + self.tr("Background(auto): x={0}, y={1}, w={2}, h={3}").format(bgq.x(), bgq.y(), bgq.width(), bgq.height())
                    + "\n" + self.tr("Next: click Measure.")
                )

        self.close()
        return True

    def _on_measure(self):
        """Use Target, then Measure in the Magnitude window (after this picker
        has closed)."""
        parent = self.parent()
        if self._on_use_target() and parent is not None and hasattr(parent, "measure"):
            QTimer.singleShot(0, parent.measure)

    def _on_active_doc_changed(self, doc):
        """Another image became active: show it. An outline drawn on the old
        image is cleared (its pixels belong to that image); re-activating the
        same image keeps it."""
        if doc is None or getattr(doc, "image", None) is None:
            return
        old = getattr(self.doc, "image", None) if self.doc is not None else None
        new = doc.image
        self.doc = doc
        if (old is not None and _image_root(old) is _image_root(new)
                and getattr(old, "shape", None) == getattr(new, "shape", None)):
            return
        self._clear_target_items()
        self.bg_item = None          # _load_image clears the scene, then places it anew
        self._load_image(keep_overlays=False)


def _combine_err(stat: Optional[float], sys: Optional[float]) -> Optional[float]:
    if stat is None and sys is None:
        return None
    a = 0.0 if stat is None else float(stat)
    b = 0.0 if sys is None else float(sys)
    return float(math.sqrt(a*a + b*b))

def _nearest_dist_stats(star_list, sources):
    if sources is None or len(sources) == 0:
        return None
    sx = sources["x"].astype(np.float64)
    sy = sources["y"].astype(np.float64)

    d = []
    for st in star_list:
        x0 = float(st.get("x", np.nan))
        y0 = float(st.get("y", np.nan))
        if not (np.isfinite(x0) and np.isfinite(y0)):
            continue
        dx = sx - x0
        dy = sy - y0
        j = int(np.argmin(dx*dx + dy*dy))
        d.append(float(np.hypot(dx[j], dy[j])))

    if not d:
        return None
    d = np.asarray(d)
    return {
        "n": int(d.size),
        "p50": float(np.percentile(d, 50)),
        "p90": float(np.percentile(d, 90)),
        "min": float(d.min()),
        "max": float(d.max()),
    }

class FullImageAnnotatedDialog(QDialog):
    """
    Shows the full image with target mask (red overlay) and background rect (gold)
    annotated, suitable for export to PNG for white papers etc.
    """
    def __init__(self, parent, img_rgb8: np.ndarray, obj_mask: np.ndarray,
                 bg_rect: QRect, target_opacity: float = 0.35,
                 qualifying_bgs=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Full Image — Target & Background Annotated"))
        self.setWindowFlag(Qt.WindowType.Window, True)
        import platform
        if platform.system() == "Darwin":
            self.setWindowFlag(Qt.WindowType.Tool, True)  
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setModal(False)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.resize(900, 700)

        self._img_rgb8 = img_rgb8
        self._obj_mask = obj_mask
        self._bg_rect = bg_rect
        self._opacity = target_opacity
        self._qualifying_bgs = list(qualifying_bgs or [])   # [(label, QRect), ...]
        self._show_qual_bg = False
        # build the annotated pixmap once
        self._annotated_pix = self._build_pixmap()

        lay = QVBoxLayout(self)

        # controls row
        ctrl = QHBoxLayout()

        opacity_tip = self.tr(
            "How strongly the red overlay tints the target: 0 = none, 1 = solid red. "
            "The saved and copied image use this setting.")
        lbl_opacity = QLabel(self.tr("Target opacity:"))
        lbl_opacity.setToolTip(opacity_tip)
        ctrl.addWidget(lbl_opacity)
        self._spn_opacity = QDoubleSpinBox()
        self._spn_opacity.setToolTip(opacity_tip)
        self._spn_opacity.setRange(0.0, 1.0)
        self._spn_opacity.setSingleStep(0.05)
        self._spn_opacity.setDecimals(2)
        self._spn_opacity.setValue(target_opacity)
        self._spn_opacity.valueChanged.connect(self._on_opacity_changed)
        ctrl.addWidget(self._spn_opacity)
        self._btn_qual = QPushButton(self.tr("Show Qualifying Backgrounds"))
        self._btn_qual.setToolTip(self.tr(
            "Shows in cyan the four extra background boxes, one per image quadrant, that "
            "Verify against 4-quadrant backgrounds measures the target against."))
        self._btn_qual.setCheckable(True)
        self._btn_qual.setEnabled(bool(self._qualifying_bgs))
        self._btn_qual.toggled.connect(self._on_toggle_qual)
        ctrl.addWidget(self._btn_qual)        
        ctrl.addStretch(1)

        self._btn_save = QPushButton(self.tr("Save Image…"))
        self._btn_save.clicked.connect(self._on_save)
        ctrl.addWidget(self._btn_save)

        self._btn_copy = QPushButton(self.tr("Copy to Clipboard"))
        self._btn_copy.clicked.connect(self._on_copy)
        ctrl.addWidget(self._btn_copy)

        btn_close = QPushButton(self.tr("Close"))
        btn_close.clicked.connect(self.close)
        ctrl.addWidget(btn_close)
        lay.addLayout(ctrl)

        # scrollable image view
        self._scene = QGraphicsScene(self)
        self._view = QGraphicsView(self._scene, self)
        self._view.setRenderHints(
            QPainter.RenderHint.Antialiasing |
            QPainter.RenderHint.SmoothPixmapTransform
        )
        self._view.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self._view.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self._view.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self._view.viewport().installEventFilter(self)        
        self._pix_item = self._scene.addPixmap(self._annotated_pix)
        self._pix_item.setToolTip(self.tr(
            "Drag to move around the image. Mouse wheel zooms at the cursor."))
        self._scene.setSceneRect(self._pix_item.boundingRect())
        lay.addWidget(self._view, 1)

        # zoom buttons
        zoom_row = QHBoxLayout()
        for label, factor, tip in [
                (self.tr("Zoom In"), 1.25, self.tr("Zoom in (or roll the mouse wheel up over the image)")),
                (self.tr("Zoom Out"), 0.8, self.tr("Zoom out (or roll the mouse wheel down over the image)")),
                (self.tr("Fit"), None, self.tr("Fit the whole image in the window")),
                ("1:1", 0.0, self.tr("Zoom to 100%: one image pixel per screen pixel"))]:
            b = QPushButton(label)
            b.setToolTip(tip)
            if factor is None:
                b.clicked.connect(self._fit)
            elif factor == 0.0:
                b.clicked.connect(self._zoom_100)
            else:
                b.clicked.connect(lambda _=False, f=factor: self._view.scale(f, f))
            zoom_row.addWidget(b)
        zoom_row.addStretch(1)
        lay.addLayout(zoom_row)

        QTimer.singleShot(0, self._fit)

    def _on_copy(self):
        QApplication.clipboard().setPixmap(self._annotated_pix)
        # brief visual feedback
        self._btn_copy.setText(self.tr("Copied!"))
        QTimer.singleShot(1500, self._reset_copy_btn)

    def _reset_copy_btn(self):
        try:
            self._btn_copy.setText(self.tr("Copy to Clipboard"))
        except RuntimeError:
            pass        

    def _build_pixmap(self) -> QPixmap:
        img = self._img_rgb8.copy()
        H, W = img.shape[:2]

        # red overlay for target mask
        if self._obj_mask is not None:
            mask = np.asarray(self._obj_mask, dtype=bool)
            if mask.shape == (H, W):
                alpha = float(self._opacity)
                base = img.astype(np.float32)
                red = np.array([255.0, 60.0, 60.0], dtype=np.float32)
                base[mask] = (1.0 - alpha) * base[mask] + alpha * red
                img = np.ascontiguousarray(base.clip(0, 255).astype(np.uint8))

        qimg = QImage(img.data, W, H, img.strides[0], QImage.Format.Format_RGB888)
        pix = QPixmap.fromImage(qimg.copy())

        # draw background rect in gold on top
        if self._bg_rect is not None and not self._bg_rect.isNull():
            painter = QPainter(pix)
            pen = QPen(QColor(255, 215, 0), 3)
            pen.setCosmetic(False)
            painter.setPen(pen)
            painter.setBrush(QColor(255, 215, 0, int(0.35 * 255)))  # translucent gold fill
            painter.drawRect(self._bg_rect)

            # label
            painter.setFont(painter.font())
            painter.setPen(QColor(255, 215, 0))
            painter.drawText(
                self._bg_rect.left() + 4,
                self._bg_rect.top() - 6,
                self.tr("Background")
            )

            # draw target bounding box outline in red
            if self._obj_mask is not None:
                mask = np.asarray(self._obj_mask, dtype=bool)
                if mask.any():
                    ys, xs = np.nonzero(mask)
                    x0, x1 = int(xs.min()), int(xs.max())
                    y0, y1 = int(ys.min()), int(ys.max())
                    pen2 = QPen(QColor(255, 80, 80), 2)
                    pen2.setStyle(Qt.PenStyle.DashLine)
                    painter.setPen(pen2)
                    painter.drawRect(QRect(x0, y0, x1 - x0, y1 - y0))
                    painter.setPen(QColor(255, 80, 80))
                    painter.drawText(x0 + 4, y0 - 6, self.tr("Target"))

            painter.end()

        # qualifying per-quadrant backgrounds (cyan) — robustness-check placements
        if self._show_qual_bg and self._qualifying_bgs:
            painter = QPainter(pix)
            pen = QPen(QColor(0, 200, 255), 3)   # cyan, distinct from gold primary
            pen.setCosmetic(False)
            painter.setPen(pen)
            painter.setBrush(QColor(0, 200, 255, int(0.35 * 255)))  # translucent cyan fill
            for _label, r in self._qualifying_bgs:
                if r is not None and not r.isNull():
                    painter.drawRect(r)
            painter.setPen(QColor(0, 200, 255))
            for label, r in self._qualifying_bgs:
                if r is not None and not r.isNull():
                    painter.drawText(r.left() + 4, r.top() - 6, f"BG {label}")
            painter.end()

        return pix

    def _on_opacity_changed(self, val):
        self._opacity = float(val)
        self._annotated_pix = self._build_pixmap()
        self._pix_item.setPixmap(self._annotated_pix)
        self._scene.setSceneRect(self._pix_item.boundingRect())

    def _fit(self):
        self._view.resetTransform()
        self._view.fitInView(self._pix_item, Qt.AspectRatioMode.KeepAspectRatio)

    def _zoom_100(self):
        self._view.resetTransform()

    def _on_toggle_qual(self, checked: bool):
        self._show_qual_bg = bool(checked)
        self._btn_qual.setText(
            self.tr("Hide Qualifying Backgrounds") if self._show_qual_bg
            else self.tr("Show Qualifying Backgrounds")
        )
        self._annotated_pix = self._build_pixmap()
        self._pix_item.setPixmap(self._annotated_pix)
        self._scene.setSceneRect(self._pix_item.boundingRect())

    def eventFilter(self, source, event):
        if source is self._view.viewport() and event.type() == QEvent.Type.Wheel:
            angle = event.angleDelta().y()
            if angle != 0:
                factor = 1.25 if angle > 0 else 0.8
                new_scale = self._view.transform().m11() * factor
                if 0.02 <= new_scale <= 200.0:
                    self._view.scale(factor, factor)
            return True
        return super().eventFilter(source, event)

    def _on_save(self):
        from PyQt6.QtWidgets import QFileDialog
        path, _ = QFileDialog.getSaveFileName(
            self, self.tr("Save Annotated Image"), "magnitude_annotated.png",
            "PNG Image (*.png);;TIFF Image (*.tiff *.tif);;All Files (*)"
        )
        if not path:
            return
        if self._annotated_pix.save(path):
            QMessageBox.information(self, self.tr("Saved"), self.tr("Saved to:\n{0}").format(path))
        else:
            QMessageBox.warning(self, self.tr("Save Failed"), self.tr("Could not save to:\n{0}").format(path))

class _ColumnScroll(QScrollArea):
    """Part of the settings column in a vertical scroll area. It asks for
    the column's own size (QScrollArea caps its hint at about 24 lines), so
    a screen with room shows it whole and unscrolled; only its minimum
    height is small. While the scroll bar shows, its width is added, so the
    column is never cut off on the right; otherwise the column keeps its
    own width."""

    def __init__(self, body: QWidget):
        super().__init__()
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setWidget(body)
        # setWidget fills the column with the window colour; let the dialog show through
        body.setAutoFillBackground(False)
        self.viewport().setAutoFillBackground(False)
        self.verticalScrollBar().rangeChanged.connect(lambda *_: self.updateGeometry())

    def _bar_width(self) -> int:
        bar = self.verticalScrollBar()
        return bar.sizeHint().width() if bar.maximum() > 0 else 0

    def sizeHint(self):
        w = self.widget()
        if w is None:
            return super().sizeHint()
        s = w.sizeHint()
        return QSize(s.width() + self._bar_width(), s.height())

    def minimumSizeHint(self):
        w = self.widget()
        if w is None:
            return super().minimumSizeHint()
        m = w.minimumSizeHint()
        return QSize(m.width() + self._bar_width(), min(m.height(), 160))


class _MeasureRunState(_RunButtonState):
    """Measure's quiet "Measured ✓" state (sfcc._RunButtonState). It also goes
    back to Measure when the plate solution changes (a re-solve keeps the
    pixels), and it never makes Measure the dialog's default button: Enter in
    the star-name box must only search."""

    def mark_done(self, doc, wcs_sig=None):
        self._wcs_sig = wcs_sig
        super().mark_done(doc)

    def rearm(self, *_):
        super().rearm(*_)
        self._btn.setDefault(False)

    def _same_image(self, doc) -> bool:
        if not super()._same_image(doc):
            return False
        sig = getattr(self.parent(), "_doc_wcs_signature", None)
        return sig is None or sig(doc) == getattr(self, "_wcs_sig", None)


class MagnitudeToolDialog(QDialog):
    """
    Magnitude and surface brightness (mag/arcsec²) of a target, calibrated on
    catalog stars in the same image.

    One click, like SFCC, SSSC and NBExtract: pick what to measure (a star, a
    box, an ellipse or a freehand outline), then Measure. Measure fetches the
    catalog stars (local Gaia XP, SIMBAD, APASS as a last resort), fits the
    zero points and measures the target, and shows the result beside the
    settings. Stars and zero points are kept per image and plate solution
    (and the settings that shape the zero points), so the next target on the
    same image measures at once. An unsolved image, or a solution that does
    not fit the pixels, is offered a plate solve, and the run carries on.

    The steps stay callable on their own (fetch_stars_from_active_doc,
    compute_zero_points, measure_object_region), and as buttons under
    Advanced for experts.
    """
    _PLATE_CHECK_TOOL = "MagTool"      # log tag of the plate-solution check

    def __init__(self, doc_manager, parent=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Magnitude / Surface Brightness"))
        self.setWindowFlag(Qt.WindowType.Window, True)
        import platform
        if platform.system() == "Darwin":
            self.setWindowFlag(Qt.WindowType.Tool, True)
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setModal(False)

        self.sys_floor_mag = 0.10  # mag (typical 0.05–0.15)
        self.object_mask = None
        self.object_geometry = None   # {"kind":..., "verts_px": Nx2} from picker/recall
        self.background_mask = None
        self.doc_manager = doc_manager
        self.main_win = parent        # the plate-solve offers and _RunButtonState use it

        self.star_list: List[dict] = []
        self.wcs = None
        self.pixscale = None

        self.object_rect = QRect()
        self.background_rect = QRect()

        self.last_zp: Dict[str, Any] = {}
        self._last_measurement = None      # dict from _record_measurement()
        self._aavso_rows = []              # list[(aav.AavsoRow, ra_deg, dec_deg)]
        self._target_name = None           # resolved STARID for the current target
        self._check_star = None            # (kname, kmag_V, star_dict) once chosen for this batch

        # One-click state
        self._running = False
        self._pinned_doc = None       # the image a run works on, whatever becomes active meanwhile
        self._stars_key = None        # WCS signature (with the shape) the star list was made for
        self._stars_gen = 0           # bumped on every fetch: a new list means new zero points
        self._zp_key = None           # what the zero points were fitted on (_zp_valid)
        self._zp_reused = False
        self._last_results_text = ""
        self._last_values = None      # headline numbers of the last measurement (summary line)
        self._picker = None
        self._pending_seed_xy = None
        self._zp_chart_plot = None    # the zero-point fit the chart shows (redrawn only when new)

        self._build_ui()
        # Factory = as built; ROI overlay opacity / padding are preview only.
        self._factory = snapshot_controls(
            self, exclude=(self.roi_opacity, self.roi_pad))
        self._load_settings()            # after the factory snapshot, so Reset still means factory
        self._update_band_controls()

        # The preview re-renders (a full-image display stretch) once switching
        # between views settles, not on every switch.
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(250)
        self._preview_timer.timeout.connect(self._update_roi_preview)

        # Follow the active view (CLAUDE.md idiom): the band hint, the target
        # preview and an open picker re-point to it. Disconnected in _shutdown.
        main = self.parent()
        self._follow_conn = None
        if main is not None and hasattr(main, "currentDocumentChanged"):
            try:
                main.currentDocumentChanged.connect(self._on_active_doc_changed)
                self._follow_conn = True
            except Exception:
                self._follow_conn = None
        self.finished.connect(self._shutdown)

    def _reset_to_factory(self):
        restore_controls(self._factory)

    # The Advanced settings kept between sessions: QSettings key, control,
    # kind. Saved on every change, so Close, Esc and Reset keep them too.
    _SETTINGS_KEYS = (
        ("MagnitudeTool/sep_sigma", "sep_sigma", int),
        ("MagnitudeTool/clip_sigma", "clip_sigma", float),
        ("MagnitudeTool/sys_floor_mag", "sys_floor_spin", float),
        ("MagnitudeTool/bg_box_px", "bg_box_size", int),
        ("MagnitudeTool/mono_band", "band_combo", str),
        ("MagnitudeTool/verify_quadrants", "chk_verify_bg", bool),
    )

    def _load_settings(self):
        """Put back the Advanced settings of the last session (a missing or
        damaged value keeps the default), then save each change as it happens."""
        s = QSettings()
        for key, attr, kind in self._SETTINGS_KEYS:
            w = getattr(self, attr)
            if not s.contains(key):
                continue
            try:
                v = s.value(key)
                if kind is bool:
                    t = str(v).strip().lower()
                    if t in ("true", "1"):
                        w.setChecked(True)
                    elif t in ("false", "0"):
                        w.setChecked(False)
                elif kind is str:
                    i = w.findText(str(v).strip().upper())
                    if i >= 0:
                        w.setCurrentIndex(i)
                else:
                    x = kind(float(v))
                    if math.isfinite(x):
                        w.setValue(x)
            except Exception:
                pass
        for key, attr, kind in self._SETTINGS_KEYS:
            w = getattr(self, attr)
            if kind is bool:
                w.toggled.connect(lambda on, k=key: QSettings().setValue(k, bool(on)))
            elif kind is str:
                w.currentTextChanged.connect(lambda t, k=key: QSettings().setValue(k, str(t)))
            else:
                w.valueChanged.connect(lambda v, k=key, c=kind: QSettings().setValue(k, c(v)))

    def _empty_preview_text(self) -> str:
        return self.tr(
            "No target yet.\n\n"
            "1. Pick what to measure: click Star above and then a star on the image, or Box, "
            "Ellipse or Freehand and drag over the object. The picker opens on the active "
            "image; the gold box there is the background, placed automatically.\n\n"
            "2. Click Measure (in the picker or below). It finds the catalog stars, fits the "
            "zero points and measures the target in one go. The image must be plate-solved; "
            "Measure offers to solve it.")

    def _build_ui(self):
        """One click: what to measure and the options on the left with Measure
        under them, and the results (hidden until the first run) on the right."""
        outer = QHBoxLayout(self)

        # ── Settings column ────────────────────────────────────────────
        self.settings_panel = QWidget()
        col = QVBoxLayout(self.settings_panel)
        col.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self.settings_panel, 0)
        # Target and Options scroll when the screen is too short for them
        # (Advanced open makes the column ~950 px); the status line, Measure
        # and Close below stay in view. A screen with room shows them whole.
        scroll_body = QWidget()
        body = QVBoxLayout(scroll_body)
        body.setContentsMargins(0, 0, 0, 0)
        self.settings_scroll = _ColumnScroll(scroll_body)
        col.addWidget(self.settings_scroll, 1)

        # --- Target: what to measure ---
        tgt = QGroupBox(self.tr("Target"))
        tl = QVBoxLayout(tgt)
        pick_lbl = QLabel(self.tr("Pick what to measure on the active image:"))
        pick_lbl.setWordWrap(True)
        tl.addWidget(pick_lbl)

        self.pick_row = QWidget()
        pr = QHBoxLayout(self.pick_row)
        pr.setContentsMargins(0, 0, 0, 0)

        def _pick_btn(text, mode, tip):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, m=mode: self.open_region_picker(mode=m))
            pr.addWidget(b)
            return b

        self.btn_pick_star = _pick_btn(self.tr("Star"), "Star (auto)", self.tr(
            "Opens the picker on the active image. Click a star there and an aperture is fitted "
            "to it."))
        self.btn_pick_box = _pick_btn(self.tr("Box"), "Box", self.tr(
            "Opens the picker on the active image. Drag a box over the object there with the "
            "left mouse button."))
        self.btn_pick_ellipse = _pick_btn(self.tr("Ellipse"), "Ellipse", self.tr(
            "Opens the picker on the active image. Drag an ellipse over the object there with "
            "the left mouse button."))
        self.btn_pick_freehand = _pick_btn(self.tr("Freehand"), "Freehand", self.tr(
            "Opens the picker on the active image. Trace round the object there with the left "
            "mouse button; the outline closes when you let go."))
        tl.addWidget(self.pick_row)

        find_row = QHBoxLayout()
        find_tip = self.tr(
            "Type a star name and press Enter or click Go to Star: SIMBAD finds its position and "
            "the picker opens with an aperture fitted to that star. Needs a plate-solved image and "
            "an internet connection.")
        self.txt_find_name = QLineEdit()
        self.txt_find_name.setToolTip(find_tip)
        self.txt_find_name.setPlaceholderText(self.tr("…or find a star by name (e.g. IRAS 17382-5308)"))
        self.txt_find_name.returnPressed.connect(self.find_star_by_name)
        self.btn_find_name = QPushButton(self.tr("Go to Star"))
        self.btn_find_name.setToolTip(find_tip)
        self.btn_find_name.clicked.connect(self.find_star_by_name)
        find_row.addWidget(self.txt_find_name, 1)
        find_row.addWidget(self.btn_find_name)
        tl.addLayout(find_row)

        # while there is no target this box says what to do, in order
        self.roi_preview = QLabel(self._empty_preview_text())
        self.roi_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.roi_preview.setWordWrap(True)
        self.roi_preview.setMinimumSize(300, 180)
        self.roi_preview.setToolTip(self.tr(
            "The target, in red, on the active image."))
        soft_text(self.roi_preview, "border: 1px solid #444;")
        tl.addWidget(self.roi_preview, 1)

        region_row = QHBoxLayout()
        self.btn_full_view = QPushButton(self.tr("Full Image View…"))
        self.btn_full_view.setToolTip(self.tr(
            "Opens the whole image with the target in red and the background box in gold, to "
            "check where they sit or to save the view as a figure (PNG or TIFF)."))
        self.btn_full_view.clicked.connect(self._open_full_image_view)
        self.btn_load_region = QPushButton(self.tr("Load Region…"))
        self.btn_load_region.setToolTip(self.tr(
            "Makes a saved region the target on this image, placed through its plate solution, "
            "so it lands on the same sky across crops, rotations and different stacks."))
        self.btn_load_region.clicked.connect(self.load_region_from_library)
        self.btn_save_region = QPushButton(self.tr("Save Region…"))
        self.btn_save_region.setToolTip(self.tr(
            "Stores the current target outline in sky coordinates under a name, so the same patch "
            "of sky can be measured on other images of this object. Needs a plate-solved image."))
        self.btn_save_region.clicked.connect(self.save_region_to_library)
        region_row.addWidget(self.btn_full_view)
        region_row.addStretch(1)
        region_row.addWidget(self.btn_load_region)
        region_row.addWidget(self.btn_save_region)
        tl.addLayout(region_row)
        body.addWidget(tgt, 1)

        # --- Options, with everything that tunes the calibration folded away ---
        opts = QGroupBox(self.tr("Options"))
        ol = QVBoxLayout(opts)
        # which catalog magnitude each channel is calibrated on (_update_band_controls)
        self.band_hint = QLabel("")
        self.band_hint.setWordWrap(True)
        soft_text(self.band_hint)
        ol.addWidget(self.band_hint)

        self.adv_toggle = QToolButton()
        self.adv_toggle.setText(self.tr("Advanced"))
        self.adv_toggle.setToolTip(self.tr(
            "Show or hide the mono band, star detection, zero-point clipping, error floor and "
            "background settings, and the individual steps."))
        self.adv_toggle.setCheckable(True)
        self.adv_toggle.setChecked(False)
        self.adv_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.adv_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.adv_toggle.setAutoRaise(True)
        ol.addWidget(self.adv_toggle)

        self.adv_panel = QWidget()
        adv_v = QVBoxLayout(self.adv_panel)
        adv_v.setContentsMargins(16, 0, 0, 0)
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)

        self.band_combo = QComboBox()
        self.band_combo.addItems(["L", "R", "G", "B"])
        self.band_combo.setCurrentText("L")
        self.band_combo.setToolTip(self.tr(
            "Mono images only: which catalog magnitude the zero point is fitted to. L and G use V, "
            "R uses R, B uses B. Narrowband: R for Hα and SII, G for OIII, B for Hβ."))
        form.addRow(self.tr("Mono/L band"), self.band_combo)
        form.labelForField(self.band_combo).setToolTip(self.band_combo.toolTip())

        self.sep_sigma = QSpinBox()
        self.sep_sigma.setRange(2, 50)
        self.sep_sigma.setValue(5)
        self.sep_sigma.setToolTip(self.tr(
            "Detection threshold for SEP source extraction, in multiples of the "
            "background noise (σ above background).\n\n"
            "Only pixels brighter than this many σ are treated as sources. This sets "
            "which stars are found for matching to the catalog and for the zero-point "
            "fit — it does NOT affect the object/background measurement itself.\n\n"
            "Lower = detects fainter stars (more matches, but more noise and spurious "
            "detections); higher = only bright, clean stars. Raise toward 8–10 for "
            "noisy data or crowded fields with many false detections; 5 suits most stacks."
        ))
        form.addRow(self.tr("SEP detect σ"), self.sep_sigma)
        form.labelForField(self.sep_sigma).setToolTip(self.sep_sigma.toolTip())

        self.clip_sigma = QDoubleSpinBox()
        self.clip_sigma.setRange(1.0, 10.0)
        self.clip_sigma.setSingleStep(0.5)
        self.clip_sigma.setValue(2.5)
        self.clip_sigma.setToolTip(self.tr(
            "Sigma-clip threshold for rejecting outlier stars when deriving the "
            "photometric zero point.\n\n"
            "Each matched star gives one ZP estimate (m_cat − m_inst); stars whose "
            "ZP deviates by more than this many standard deviations from the median "
            "are discarded, over 3 iterations, before the final ZP is taken.\n\n"
            "Lower = more aggressive rejection (cleaner fit, fewer stars); "
            "higher = keeps more stars. 2.5 is a good default; drop toward 2.0 for "
            "crowded or blended fields, raise toward 3.0 if too few stars survive."
        ))
        form.addRow(self.tr("ZP sigma-clip"), self.clip_sigma)
        form.labelForField(self.clip_sigma).setToolTip(self.clip_sigma.toolTip())

        self.sys_floor_spin = QDoubleSpinBox()
        self.sys_floor_spin.setRange(0.0, 1.0)
        self.sys_floor_spin.setDecimals(3)
        self.sys_floor_spin.setSingleStep(0.01)
        self.sys_floor_spin.setValue(float(getattr(self, "sys_floor_mag", 0.10) or 0.0))
        self.sys_floor_spin.setToolTip(self.tr(
            "Systematic uncertainty floor, in magnitudes, added in quadrature to the "
            "statistical error: total σ = √(σ_stat² + σ_sys²).\n\n"
            "This is a conservative catch-all for effects not captured by photon/"
            "background statistics — zero-point color term, narrowband-to-broadband "
            "mapping, flat-field residuals, and background-placement sensitivity.\n\n"
            "The reported ± value is 3× the combined σ (total 3σ). 0.10 mag is a "
            "defensible default for calibrated narrowband surface photometry; raise it "
            "if you know your calibration is less certain, lower only with justification."
        ))
        form.addRow(self.tr("Systematic floor (mag)"), self.sys_floor_spin)
        form.labelForField(self.sys_floor_spin).setToolTip(self.sys_floor_spin.toolTip())

        self.bg_box_size = QSpinBox()
        self.bg_box_size.setRange(10, 300)
        self.bg_box_size.setSingleStep(5)
        self.bg_box_size.setValue(50)
        self.bg_box_size.setToolTip(self.tr(
            "Side length, in pixels, of the automatically-placed background sampling "
            "box (the box is square).\n\n"
            "The tool searches for the darkest, most source-free region of this size "
            "to estimate the sky background that's subtracted from the object. The same "
            "size is used for the four per-quadrant boxes in the robustness check.\n\n"
            "Larger = more pixels, lower background noise (σ ∝ 1/√area), but harder to "
            "fit into a clean gap in a crowded or nebulosity-filled field; smaller = "
            "fits tight gaps but noisier. 50 px is a good balance for most fields."
        ))
        form.addRow(self.tr("Auto background box (px)"), self.bg_box_size)
        form.labelForField(self.bg_box_size).setToolTip(self.bg_box_size.toolTip())
        # One connection for the life of the window (each picker used to add
        # its own and never remove it, so closed pickers kept re-placing
        # their background).
        self.bg_box_size.valueChanged.connect(self._on_bg_box_changed)

        err_hint = QLabel(self.tr(
            "Results report total 3σ: sqrt(stat² + sys_floor²). "
            "AAVSO rows export the 1σ statistical error only."
        ))
        err_hint.setWordWrap(True)
        soft_text(err_hint)
        form.addRow(err_hint)

        self.chk_verify_bg = QCheckBox(self.tr("Verify against 4-quadrant backgrounds"))
        self.chk_verify_bg.setToolTip(self.tr(
            "Also measures the target's surface brightness against four more background boxes, one "
            "per image quadrant, and compares how much it moves with the 3σ error. Needs a "
            "plate-solved image."))
        self.chk_verify_bg.setChecked(False)
        form.addRow(self.chk_verify_bg)

        self.roi_opacity = QDoubleSpinBox()
        self.roi_opacity.setToolTip(self.tr(
            "How strongly the red overlay tints the target in the preview: 0 = none, "
            "1 = solid red. Display only."))
        self.roi_opacity.setRange(0.0, 1.0)
        self.roi_opacity.setSingleStep(0.05)
        self.roi_opacity.setDecimals(2)
        self.roi_opacity.setValue(0.25)
        self.roi_opacity.valueChanged.connect(self._update_roi_preview)

        self.roi_pad = QSpinBox()
        self.roi_pad.setToolTip(self.tr(
            "How much of the image around the target the preview shows, in pixels. "
            "Display only."))
        self.roi_pad.setRange(0, 200)
        self.roi_pad.setSingleStep(5)
        self.roi_pad.setValue(20)
        self.roi_pad.setSuffix(" px")
        self.roi_pad.valueChanged.connect(self._update_roi_preview)
        # the two display-only preview controls share a row
        prev_row = QHBoxLayout()
        prev_row.addWidget(self.roi_opacity)
        pad_lbl = QLabel(self.tr("padding"))
        pad_lbl.setToolTip(self.roi_pad.toolTip())
        prev_row.addWidget(pad_lbl)
        prev_row.addWidget(self.roi_pad)
        form.addRow(self.tr("Overlay opacity"), prev_row)
        form.labelForField(prev_row).setToolTip(self.roi_opacity.toolTip())
        adv_v.addLayout(form)

        steps_note = QLabel(self.tr(
            "Measure runs these steps itself and reuses them while the image and its plate "
            "solution stay the same."))
        steps_note.setWordWrap(True)
        soft_text(steps_note)
        adv_v.addWidget(steps_note)
        steps = QHBoxLayout()
        self.btn_fetch = QPushButton(self.tr("Fetch Catalog Stars"))
        self.btn_fetch.setToolTip(self.tr(
            "Finds reference stars with known B, V and R magnitudes in this frame (local Gaia XP "
            "library, SIMBAD, and APASS as a fallback). Needs a plate-solved image; the list is "
            "cached on the image."))
        self.btn_fetch.clicked.connect(self._run_fetch_only)
        self.btn_zp = QPushButton(self.tr("Compute Zero Points"))
        self.btn_zp.setToolTip(self.tr(
            "Detects stars in the image, matches them to the catalog stars and measures each one, "
            "then fits the zero point (catalog minus measured magnitude) for each channel. "
            "Fetches the catalog stars first when needed."))
        self.btn_zp.clicked.connect(self._run_zp_only)
        self.btn_zp_plot = QPushButton(self.tr("Show ZP Graphs…"))
        self.btn_zp_plot.setToolTip(self.tr(
            "Plots catalog against measured magnitude for every matched star, with the zero-point "
            "line. Blue points were used, red ones clipped. A tight straight line means a good "
            "calibration."))
        self.btn_zp_plot.clicked.connect(self.show_zp_graphs)
        self.btn_zp_plot.setEnabled(False)
        steps.addWidget(self.btn_fetch)
        steps.addWidget(self.btn_zp)
        adv_v.addLayout(steps)
        steps2 = QHBoxLayout()
        steps2.addWidget(self.btn_zp_plot)
        self.btn_clear_all = QPushButton(self.tr("Clear All"))
        self.btn_clear_all.setToolTip(self.tr(
            "Forgets the catalog stars, zero points and target, including the star list cached on "
            "the active image, so the next Measure starts from scratch."))
        self.btn_clear_all.clicked.connect(self.clear_all)
        steps2.addWidget(self.btn_clear_all)
        steps2.addStretch(1)
        adv_v.addLayout(steps2)
        self.adv_panel.setVisible(False)
        ol.addWidget(self.adv_panel)
        self.adv_toggle.toggled.connect(self._toggle_advanced)
        self.band_combo.currentIndexChanged.connect(lambda _i: self._update_band_controls())
        body.addWidget(opts)

        # --- Status, run, close ---
        self.lbl_info = QLabel(self.tr(
            "Measures the magnitude and surface brightness of a target on the active image (the "
            "image window you clicked last), calibrated on catalog stars in the same image. It "
            "needs a plate solution and offers to make one."))
        self.lbl_info.setWordWrap(True)
        self.lbl_info.setMinimumWidth(320)
        self.lbl_info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        col.addWidget(self.lbl_info)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setMaximumHeight(6)
        self.progress_bar.setVisible(False)
        col.addWidget(self.progress_bar)

        actions = QHBoxLayout()
        self.btn_reset = make_reset_button(self)
        self.btn_reset.clicked.connect(self._reset_to_factory)
        actions.addWidget(self.btn_reset)
        actions.addStretch(1)
        self.btn_close = QPushButton(self.tr("Close"))
        self.btn_close.clicked.connect(self.reject)
        actions.addWidget(self.btn_close)
        self.btn_measure = QPushButton(self.tr("Measure"))
        run_tip = self.tr(
            "Finds the catalog stars, fits the zero points and measures the target, all in one go.\n"
            "The stars and zero points are kept for this image, so the next target measures at once.")
        self.btn_measure.setToolTip(run_tip)
        self.btn_measure.setStyleSheet(_primary_button_sheet())
        self.btn_measure.clicked.connect(self.measure)
        actions.addWidget(self.btn_measure)
        col.addLayout(actions)
        # After a run: a quiet "Measured ✓" until something relevant changes
        # (another target, a setting, another view, an edit or a re-solve).
        self._run_state = _MeasureRunState(
            self, self.btn_measure, self.tr("Measure"), self.tr("Measured ✓"), run_tip,
            self.tr("This target is measured. It turns back into Measure when you pick another "
                    "target,\nchange a setting, switch to another image, edit it or solve it again."))
        self._run_state.watch(self.band_combo, self.sep_sigma, self.clip_sigma,
                              self.sys_floor_spin, self.bg_box_size, self.chk_verify_bg)

        # Grip + help: their own row at the bottom of the column
        from setiastro.saspro.shortcuts import ShortcutGrip
        grip_row = QHBoxLayout()
        grip_row.setContentsMargins(0, 0, 0, 0)
        grip_row.addWidget(ShortcutGrip("magnitude_tool", self))
        grip_row.addStretch(1)
        grip_row.addWidget(make_help_button("magnitude_tool", self))
        col.addLayout(grip_row)

        # ── Results: summary, the full report, the zero-point fit, AAVSO ──
        self.results_panel = QWidget()
        rl = QVBoxLayout(self.results_panel)
        rl.setContentsMargins(0, 0, 0, 0)
        self.summary_label = QLabel("")
        self.summary_label.setWordWrap(True)
        self.summary_label.setTextFormat(Qt.TextFormat.RichText)
        self.summary_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        rl.addWidget(self.summary_label)

        self.results_text = QPlainTextEdit()
        self.results_text.setReadOnly(True)
        self.results_text.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        from PyQt6.QtGui import QFontDatabase
        self.results_text.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.results_text.setMinimumSize(520, 220)
        rl.addWidget(self.results_text, 1)

        self.zp_figure = Figure(figsize=(7.0, 2.4), dpi=100)
        self.zp_canvas = FigureCanvas(self.zp_figure)
        self.zp_canvas.setMinimumHeight(220)
        self.zp_canvas.setToolTip(self.tr(
            "Catalog against measured magnitude for every matched star, with the zero-point line. "
            "Blue points were used, red ones clipped."))
        rl.addWidget(self.zp_canvas)

        res_btns = QHBoxLayout()
        self.btn_copy_results = QPushButton(self.tr("Copy to Clipboard"))
        self.btn_copy_results.setToolTip(self.tr("Copies the full report above, for an observing log."))
        self.btn_copy_results.clicked.connect(
            lambda: QApplication.clipboard().setText(self._last_results_text or ""))
        self.btn_pop_results = QPushButton(self.tr("Open in Window"))
        self.btn_pop_results.setToolTip(self.tr(
            "Opens this report in its own window, which stays open: measure the next target and "
            "compare the two."))
        self.btn_pop_results.clicked.connect(self._pop_out_results)
        res_btns.addWidget(self.btn_copy_results)
        res_btns.addWidget(self.btn_pop_results)
        res_btns.addStretch(1)
        rl.addLayout(res_btns)

        # --- AAVSO submission ---
        aavso_group = QGroupBox(self.tr("AAVSO Submission"))
        av = QHBoxLayout(aavso_group)

        self.btn_identify = QPushButton(self.tr("Identify Target…"))
        self.btn_identify.setToolTip(self.tr(
            "Looks up the object at the target's position in SIMBAD (within 5″) and its AAVSO/VSX "
            "name, which becomes the STARID when you add the measurement to the batch. Needs internet."))
        self.btn_identify.clicked.connect(self.identify_target)
        av.addWidget(self.btn_identify)

        self.btn_add_batch = QPushButton(self.tr("Add Measurement → AAVSO Batch"))
        self.btn_add_batch.setToolTip(self.tr(
            "Turns the last measurement into AAVSO Extended rows (one per color channel, or "
            "one for mono) and adds them to the batch. Asks for the STARID, a check star and "
            "anything the header lacks."))
        self.btn_add_batch.clicked.connect(self.add_last_measurement_to_batch)
        av.addWidget(self.btn_add_batch)

        self.btn_aavso = QPushButton(self.tr("AAVSO Batch…"))
        self.btn_aavso.setToolTip(self.tr(
            "Opens the batch to review rows, delete bad ones and export the AAVSO Extended file "
            "for upload. Available once a measurement has been added."))
        self.btn_aavso.clicked.connect(self.open_aavso_batch)
        av.addWidget(self.btn_aavso)
        av.addStretch(1)
        rl.addWidget(aavso_group)

        self.results_panel.setVisible(False)
        outer.addWidget(self.results_panel, 1)

        self._refresh_aavso_button()
        self.setMinimumSize(0, 0)     # compact until the first run's results

    # ── one-click plumbing ──────────────────────────────────────────────

    def changeEvent(self, ev):
        from setiastro.saspro.widgets.theme_colors import PALETTE_EVENTS, restyle
        if (ev.type() in PALETTE_EVENTS and getattr(self, "btn_measure", None) is not None
                and not getattr(getattr(self, "_run_state", None), "done", False)):
            restyle(self.btn_measure, _primary_button_sheet())
        super().changeEvent(ev)

    def reject(self):
        if self._running:
            return            # a run is pumping events; closing now would pull the dialog out from under it
        super().reject()

    def _shutdown(self, *_):
        """The window closed: drop the active-view connection (guarded, so the
        hook can't fire after close), the run button's, and an open picker."""
        if self._follow_conn:
            try:
                self.parent().currentDocumentChanged.disconnect(self._on_active_doc_changed)
            except Exception:
                pass
        self._follow_conn = None
        self._preview_timer.stop()
        try:
            self._run_state.shutdown()
        except Exception:
            pass
        p = self._live_picker()
        if p is not None:
            p.close()

    def _set_running(self, on: bool):
        self._running = bool(on)
        for w in (self.settings_panel, self.results_panel):
            w.setEnabled(not on)
        p = self._live_picker()
        if p is not None:
            p.btn_measure.setEnabled(not on)
        self.progress_bar.setVisible(bool(on))
        QApplication.processEvents()

    def _toggle_advanced(self, on: bool):
        self.adv_panel.setVisible(bool(on))
        self.adv_toggle.setArrowType(Qt.ArrowType.DownArrow if on else Qt.ArrowType.RightArrow)
        if on and self.isVisible():
            self._grow_for_column()

    def _grow_for_column(self):
        """Make the window tall enough to show the whole settings column
        unscrolled, as far as its screen allows; the column scrolls beyond
        that. Keeps the window on the screen. (Unfolding Advanced used to
        force the window to the column's minimum, ~850 px, squeezing the
        Advanced rows, and past the bottom of a shorter screen.)"""
        try:
            # the parents' size hints are cached until their layouts run
            w = self.adv_panel
            while w is not None and w is not self:
                w.updateGeometry()
                w = w.parentWidget()
            sa = self.settings_scroll
            body = sa.widget()
            # what the scroll area gives the column: its height for this
            # width (word-wrapped labels), never less than its minimum
            req = body.minimumSizeHint().height()
            if body.hasHeightForWidth():
                req = max(req, body.heightForWidth(sa.viewport().width()))
            need = self.height() + req - sa.viewport().height()
            if need <= self.height():
                return
            scr = self.screen().availableGeometry() if self.screen() is not None else None
            if scr is not None:
                title = max(self.frameGeometry().height() - self.height(), 40)
                need = min(need, scr.height() - title)
            if need <= self.height():
                return
            self.resize(self.width(), need)
            if scr is not None:
                g = self.frameGeometry()
                dy = min(0, scr.bottom() - g.bottom())
                if dy:
                    self.move(g.left(), max(scr.top(), g.top() + dy))
        except Exception:
            pass

    def _point_at_advanced(self, widget, text: str):
        """point_at a control in the folded Advanced section: unfold it first
        (point_at shows nothing on a hidden widget)."""
        if not self.adv_toggle.isChecked():
            self.adv_toggle.setChecked(True)
            # lay the section out now: point_at scrolls the control into view
            # by where it sits
            QCoreApplication.sendPostedEvents(None, QEvent.Type.LayoutRequest.value)
        point_at(widget, text)

    def _live_picker(self):
        """The open picker window, or None (closed pickers delete themselves)."""
        p = self._picker
        if p is None:
            return None
        try:
            if sip.isdeleted(p) or not p.isVisible():
                return None
        except RuntimeError:
            return None
        return p

    def _on_active_doc_changed(self, doc):
        """Another view became active: re-point the band hint, the preview and
        an open picker. A run in progress stays on the image it started on."""
        if self._running:
            return
        try:
            self._update_band_controls()
        except Exception:
            pass
        if self.object_mask is not None:
            self._preview_timer.start()
        p = self._live_picker()
        if p is not None and doc is not None:
            p._on_active_doc_changed(doc)

    def _on_bg_box_changed(self, _v):
        p = self._live_picker()
        if p is not None:
            p._on_find_background()
        elif not self.background_rect.isNull():
            # Placed again at the new size when the target is measured.
            self.background_rect = QRect()

    @staticmethod
    def _header_of(doc):
        meta = getattr(doc, "metadata", {}) or {}
        return meta.get("wcs_header") or meta.get("original_header") or meta.get("header")

    def _doc_wcs_signature(self, doc):
        """Where the plate solution puts the image's corners and centre, with
        the image size: equal signatures mean the same pixels-to-sky mapping,
        whatever cards express it. None when the image has no celestial WCS."""
        img = getattr(doc, "image", None) if doc is not None else None
        if img is None:
            return None
        try:
            wcs, _ps = _build_wcs_and_pixscale(self._header_of(doc))
            if wcs is None:
                return None
            w2 = wcs.celestial if hasattr(wcs, "celestial") else wcs
            if not getattr(w2, "has_celestial", False):
                return None
            H, W = img.shape[:2]
            pts = np.array([[0, 0], [W - 1, 0], [0, H - 1], [W - 1, H - 1],
                            [(W - 1) / 2.0, (H - 1) / 2.0]], dtype=np.float64)
            sky = np.asarray(w2.all_pix2world(pts, 0), dtype=np.float64)
            if not np.all(np.isfinite(sky)):
                return None
            return (int(H), int(W)) + tuple(np.round(sky.ravel(), 7).tolist())
        except Exception:
            return None

    def _ensure_plate_solution(self, doc=None, text: str = "") -> bool:
        """The image has a celestial WCS, or the user had it solved just now
        (plate_solution_check.offer_plate_solve: Plate Solve and Retry).
        `text` replaces the offer's standard explanation."""
        if doc is None:
            _img, _hdr, doc = self._get_active_image_and_header()
        if doc is None or getattr(doc, "image", None) is None:
            QMessageBox.warning(self, self.tr("No Image"), self.tr(
                "Open an image first (File > Open, or drag a file onto SASpro), then click its "
                "window so it is the active image."))
            return False
        if self._doc_wcs_signature(doc) is not None:
            return True
        from setiastro.saspro.plate_solution_check import offer_plate_solve
        self.lbl_info.setText(self.tr("This image isn't plate-solved yet."))
        if not offer_plate_solve(self, doc, tool=self.tr("The Magnitude tool"), text=text):
            return False
        if self._doc_wcs_signature(doc) is None:
            QMessageBox.warning(self, self.tr("Plate Solve Failed"), self.tr(
                "The Plate Solver finished, but the image still has no usable plate solution."))
            return False
        self.lbl_info.setText(self.tr("Plate solved. Measuring…"))
        return True

    def _solve_doc(self, doc) -> bool:
        """Plate-solve `doc` in place with the Plate Solver's usual chain."""
        from setiastro.saspro.plate_solver import plate_solve_doc_inplace
        self.lbl_info.setText(self.tr("Plate solving…"))
        QApplication.processEvents()
        try:
            ok, res = plate_solve_doc_inplace(self.main_win or self, doc, QSettings())
        except Exception as e:
            ok, res = False, str(e)
        if not ok:
            QMessageBox.warning(self, self.tr("Plate Solve Failed"), self.tr(
                "The Plate Solver could not solve this image:\n\n{0}").format(res))
            return False
        return True

    def _calib_state(self):
        """(image root, shape, WCS signature, zero-point settings) of the image
        a run works on, or None."""
        img, _hdr, doc = self._get_active_image_and_header()
        if img is None:
            return None
        a = np.asarray(img)
        mono = a.ndim == 2 or (a.ndim == 3 and a.shape[2] == 1)
        settings = (int(self.sep_sigma.value()), round(float(self.clip_sigma.value()), 6),
                    self.band_combo.currentText().strip().upper() if mono else None)
        return _image_root(img), tuple(a.shape), self._doc_wcs_signature(doc), settings

    def _remember_zp_key(self):
        st = self._calib_state()
        if st is None:
            self._zp_key = None
            return
        root, shape, sig, settings = st
        try:
            ref = weakref.ref(root)
        except TypeError:
            ref = (lambda r=root: r)
        self._zp_key = (ref, shape, sig, settings, self._stars_gen)

    def _stars_valid(self) -> bool:
        """The star list was made through this image's current plate solution."""
        _img, _hdr, doc = self._get_active_image_and_header()
        return (bool(self.star_list) and self._stars_key is not None
                and self._stars_key == self._doc_wcs_signature(doc))

    def _zp_valid(self) -> bool:
        """The zero points were fitted on these pixels, through this plate
        solution, from this star list and with these settings."""
        if not self.last_zp or self._zp_key is None or not self._stars_valid():
            return False
        st = self._calib_state()
        if st is None:
            return False
        root, shape, sig, settings = st
        ref, kshape, ksig, ksettings, kgen = self._zp_key
        return (ref() is root and kshape == shape and ksig == sig
                and ksettings == settings and kgen == self._stars_gen)

    def _forget_stars(self):
        self.star_list = []
        self._stars_key = None
        self.last_zp = {}
        self._zp_key = None

    def _ensure_zero_points(self) -> bool:
        """Catalog stars and zero points for the image a run works on: reused
        when they were made for this image and plate solution (and these
        settings), fetched and fitted otherwise. A re-solve accepted on the
        way starts over on the new solution."""
        self._zp_reused = False
        for _attempt in range(3):
            if self._zp_valid():
                self._zp_reused = True
                return True
            if not self._stars_valid():
                got = self.fetch_stars_from_active_doc()
                if got == "retry":
                    self._forget_stars()
                    continue
                if not got:
                    return False
            res = self.compute_zero_points()
            if res == "retry":
                self._forget_stars()
                continue
            return bool(res)
        return False

    def _target_fits(self, img) -> bool:
        """There is a target for this image; otherwise show where to pick one."""
        H, W = np.asarray(img).shape[:2]
        m = self.object_mask
        if m is None and not self.object_rect.isNull():
            return True                      # a rect target wired in from outside
        if m is None or np.count_nonzero(m) < 25:
            dlg = self.open_region_picker()
            if dlg is not None:
                point_at(dlg.view, self.tr(
                    "Pick what to measure first: choose Star (auto) in the list and click a star, "
                    "or hold the left mouse button and drag over the object. Then click Measure."))
            return False
        if np.asarray(m).shape != (H, W):
            point_at(self.pick_row, self.tr(
                "The target was picked on a different image (its size does not match the active "
                "image). Click the window of the image you picked it on, or pick it again here."))
            return False
        return True

    def measure(self):
        """One click: the catalog stars and zero points (reused while the image
        and its plate solution stay the same), then the target's magnitude and
        surface brightness, shown beside the settings. Returns True when it
        measured."""
        if self._running:
            return False
        img, _hdr, doc = self._get_active_image_and_header()
        if img is None:
            QMessageBox.warning(self, self.tr("No Image"), self.tr(
                "Open an image first (File > Open, or drag a file onto SASpro), then click its "
                "window so it is the active image."))
            return False
        if not self._target_fits(img):
            return False
        if not self._ensure_plate_solution(doc):
            return False
        t0 = time.perf_counter()
        self._pinned_doc = doc
        self._set_running(True)
        ok = False
        try:
            if self._ensure_zero_points():
                ok = bool(self.measure_object_region())
        finally:
            self._pinned_doc = None
            self._set_running(False)
        if ok:
            self._show_results(time.perf_counter() - t0)
            self._run_state.mark_done(doc, self._doc_wcs_signature(doc))
        return ok

    def _run_fetch_only(self):
        """Advanced: fetch the catalog stars, nothing else."""
        if self._running:
            return
        img, _hdr, doc = self._get_active_image_and_header()
        if img is None:
            QMessageBox.warning(self, self.tr("No Data"), self.tr(
                "Open an image first (File > Open, or drag a file onto SASpro), then click its "
                "window so it is the active image."))
            return
        if not self._ensure_plate_solution(doc):
            return
        self._pinned_doc = doc
        self._set_running(True)
        try:
            for _attempt in range(3):
                if self.fetch_stars_from_active_doc() != "retry":
                    break
        finally:
            self._pinned_doc = None
            self._set_running(False)

    def _run_zp_only(self):
        """Advanced: catalog stars (when needed) and a fresh zero-point fit,
        without measuring."""
        if self._running:
            return
        img, _hdr, doc = self._get_active_image_and_header()
        if img is None:
            QMessageBox.warning(self, self.tr("No Data"), self.tr(
                "Open an image first (File > Open, or drag a file onto SASpro), then click its "
                "window so it is the active image."))
            return
        if not self._ensure_plate_solution(doc):
            return
        self._zp_key = None              # fit again even if the cached one still fits
        self._pinned_doc = doc
        self._set_running(True)
        try:
            self._ensure_zero_points()
        finally:
            self._pinned_doc = None
            self._set_running(False)

    def _finish_measurement(self, text: str, values: dict) -> bool:
        """measure_object_region's report: shown in the results panel (Measure
        adds the timing). Was a separate results window per measurement."""
        self._last_results_text = text
        self._last_values = values
        if not self._running:
            self._show_results(None)
        return True

    def _show_results(self, seconds=None):
        from html import escape
        zp = self.last_zp or {}
        v = self._last_values or {}

        def f3(x):
            return "N/A" if x is None else f"{x:.3f}"

        def f2(x):
            return "N/A" if x is None else f"{x:.2f}"

        lines = []
        if seconds is not None:
            lines.append(self.tr("<b>Measured</b> in {0:.1f} s.").format(seconds))
        else:
            lines.append(self.tr("<b>Measured</b>."))
        n_xp = int(zp.get("n_xp") or 0)
        if zp.get("mode") == "mono":
            n_min = int(zp.get("n") or 0)
            lines.append(self.tr(
                "Zero point from {0} catalog stars ({1}), {2} of them with Gaia XP magnitudes."
            ).format(n_min, escape(str(zp.get("magkey") or "")), n_xp))
        else:
            nR, nG, nB = (int(zp.get(k) or 0) for k in ("n_R", "n_G", "n_B"))
            n_min = min(nR, nG, nB)
            lines.append(self.tr(
                "Zero points from {0} / {1} / {2} catalog stars (R / G / B), {3} of them with Gaia "
                "XP magnitudes.").format(nR, nG, nB, n_xp))
        if self._zp_reused:
            lines.append(self.tr(
                "Stars and zero points reused: same image, plate solution and settings."))

        if v.get("mode") == "mono":
            lines.append(self.tr("m = <b>{0}</b> ± {1} (band {2}, total 3σ)").format(
                f3(v.get("m")), f3(v.get("m3")), escape(str(v.get("band") or ""))))
            if v.get("mu") is not None:
                lines.append(self.tr("μ = <b>{0}</b> ± {1} mag/arcsec²").format(
                    f2(v.get("mu")), f2(v.get("mu3"))))
        elif v:
            m, m3 = v.get("m") or (None,) * 3, v.get("m3") or (None,) * 3
            lines.append(self.tr("m (R, G, B) = <b>{0}, {1}, {2}</b> ± {3}, {4}, {5} (total 3σ)").format(
                f3(m[0]), f3(m[1]), f3(m[2]), f3(m3[0]), f3(m3[1]), f3(m3[2])))
            mu = v.get("mu")
            if mu is not None:
                mu3 = v.get("mu3") or (None,) * 3
                lines.append(self.tr("μ (R, G, B) = <b>{0}, {1}, {2}</b> ± {3}, {4}, {5} mag/arcsec²").format(
                    f2(mu[0]), f2(mu[1]), f2(mu[2]), f2(mu3[0]), f2(mu3[1]), f2(mu3[2])))

        warns = []
        if 0 < n_min < 12:
            warns.append(self.tr("Only {0} catalog stars set the zero point; it rests on few stars.").format(n_min))
        crowd = getattr(self, "_last_crowd_note", "")
        if crowd:
            warns.append(crowd)
        for w in warns:
            lines.append('<span style="color:#e0a030;">⚠ %s</span>' % escape(w))
        self.summary_label.setText("<br>".join(lines))

        self.results_text.setPlainText(self._last_results_text or "")
        if zp.get("plot") is not self._zp_chart_plot:     # reused zero points: same chart (~1 s to draw)
            self._draw_zp_chart()
            self._zp_chart_plot = zp.get("plot")
        self.btn_zp_plot.setEnabled(bool(zp.get("plot")))
        self.lbl_info.setText(self.tr(
            "Done. Pick another target and click Measure; the zero points are reused for this "
            "image."))
        first = not self.results_panel.isVisible()
        self.results_panel.setVisible(True)
        if first:
            _grow_to_fit(self, results_w=640, min_h=760)

    def _draw_zp_chart(self):
        """The zero-point fit of the last run, one panel per channel (the
        Show ZP Graphs window shows the same, larger)."""
        fig = self.zp_figure
        fig.clear()
        plots = (self.last_zp or {}).get("plot") or {}
        names = [n for n in ("R", "G", "B") if n in plots] or list(plots.keys())
        for i, name in enumerate(names):
            p = plots[name] or {}
            ax = fig.add_subplot(1, len(names), i + 1)
            xa = np.asarray(p.get("x", []), dtype=float)
            ya = np.asarray(p.get("y", []), dtype=float)
            kept = p.get("kept", None)
            if kept is not None and len(kept) == len(xa):
                km = np.asarray(kept, dtype=bool)
                ax.scatter(xa[~km], ya[~km], s=7, alpha=0.5, color="red",
                           label=self.tr("clipped ({0})").format(int((~km).sum())), zorder=2)
                ax.scatter(xa[km], ya[km], s=7, alpha=0.8, color="C0",
                           label=self.tr("fit ({0})").format(int(km.sum())), zorder=3)
                ax.legend(fontsize=6, loc="upper left")
            else:
                ax.scatter(xa, ya, s=7, alpha=0.8, color="C0")
            z = p.get("zp", None)
            if z is not None and xa.size:
                lo, hi = float(np.nanmin(xa)), float(np.nanmax(xa))
                ax.plot([lo, hi], [lo + float(z), hi + float(z)], linewidth=1.5, color="C1")
            label = self.tr("Mono") if name == "Mono" else name
            ax.set_title(label + (f"   ZP = {float(z):.3f}" if z is not None else ""), fontsize=8)
            ax.set_xlabel(self.tr("measured  −2.5 log10(flux)"), fontsize=7)
            if i == 0:
                ax.set_ylabel(self.tr("catalog mag"), fontsize=7)
            ax.tick_params(labelsize=6)
            ax.grid(True, alpha=0.25)
        try:
            fig.tight_layout()
        except Exception:
            pass
        self.zp_canvas.draw_idle()

    def _pop_out_results(self):
        if not self._last_results_text:
            return
        dlg = _ResultsDialog(self, self.tr("Magnitude Results"), self._last_results_text)
        dlg.show()
        dlg.raise_()

    def _open_full_image_view(self):
        if self.object_mask is None:
            point_at(self.pick_row, self.tr(
                "No target yet. Pick what to measure first: click Star and then a star on the "
                "image, or Box, Ellipse or Freehand and outline the object."))
            return

        try:
            disp = self._doc_image_rgb01_for_display()
        except Exception as e:
            QMessageBox.warning(self, self.tr("No Image"), str(e))
            return

        img_rgb8 = np.ascontiguousarray(
            (np.clip(disp, 0, 1) * 255).astype(np.uint8)
        )

        opacity = float(self.roi_opacity.value()) if hasattr(self, "roi_opacity") else 0.35

        # Compute qualifying per-quadrant backgrounds on the LINEAR image, so the
        # boxes drawn here are exactly the placements the robustness check measures.
        qual_bgs = []
        try:
            img, _hdr, _doc = self._get_active_image_and_header()
            if img is not None:
                img_f = _to_float_image(img)
                box = int(self.bg_box_size.value()) if hasattr(self, "bg_box_size") else 50
                px, py, pw, ph = (self.background_rect.x(), self.background_rect.y(),
                                  self.background_rect.width(), self.background_rect.height())
                quads = mreg.find_quadrant_backgrounds(
                    img_f, box=box, margin=100, auto_rect_box=auto_rect_box,
                    exclude_rect=(px, py, pw, ph) if not self.background_rect.isNull() else None)
                qual_bgs = [(lbl, QRect(int(x), int(y), int(w), int(h)))
                            for (lbl, x, y, w, h) in quads]
        except Exception:
            qual_bgs = []

        dlg = FullImageAnnotatedDialog(
            parent=self,
            img_rgb8=img_rgb8,
            obj_mask=self.object_mask,
            bg_rect=self.background_rect,
            target_opacity=opacity,
            qualifying_bgs=qual_bgs,
        )
        dlg.show()
        dlg.raise_()

    def save_region_to_library(self):
        if self.object_mask is None or np.count_nonzero(self.object_mask) < 25:
            point_at(self.pick_row, self.tr(
                "Nothing to save yet. Pick the target first (Star, Box, Ellipse or Freehand), then "
                "click Save Region… again."))
            return
        _img, hdr, doc = self._get_active_image_and_header()
        if self._doc_wcs_signature(doc) is None:
            if not self._ensure_plate_solution(doc, text=self.tr(
                    "Regions are stored in sky coordinates, so saving one needs a plate-solved "
                    "image. This image isn't solved yet.")):
                return
            _img, hdr, doc = self._get_active_image_and_header()
        wcs, pixscale = _build_wcs_and_pixscale(hdr)

        geom = getattr(self, "object_geometry", None)
        if geom and geom.get("verts_px") is not None:
            kind = geom.get("kind", "freehand")
            verts_px = np.asarray(geom["verts_px"], dtype=np.float64)
        else:
            # fallback: rebuild a box polygon from the mask bbox
            ys, xs = np.nonzero(self.object_mask)
            x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
            kind = "box"
            verts_px = mreg.densify_polygon(
                [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], per_edge=16)

        obj_default = _header_str(hdr, "OBJECT")
        name, ok = QInputDialog.getText(self, self.tr("Save Region"), self.tr("Region name:"),
                                        text=(obj_default or ""))
        if not ok or not name.strip():
            return
        name = name.strip()

        region = mreg.build_sky_region(name, kind, verts_px, self.object_mask, wcs,
                                       object_name=obj_default, pixscale=pixscale)
        lib = mreg.RegionLibrary()
        if lib.get(name) is not None:
            if QMessageBox.question(
                self, self.tr("Overwrite"), self.tr("Region '{0}' already exists. Overwrite?").format(name),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            ) != QMessageBox.StandardButton.Yes:
                return
        lib.add(region, overwrite=True)

        ctr = (f"RA={region.ra_center:.5f}, Dec={region.dec_center:.5f}"
               if region.ra_center is not None else self.tr("center N/A"))
        QMessageBox.information(self, self.tr("Saved"), self.tr("Saved region '{0}'.\n{1}\n\n{2}").format(name, ctr, lib.path))

    def load_region_from_library(self):
        img, hdr, _doc = self._get_active_image_and_header()
        if img is None:
            QMessageBox.warning(self, self.tr("No Image"), self.tr(
                "Open an image first (File > Open, or drag a file onto SASpro), then click its "
                "window so it is the active image."))
            return
        lib = mreg.RegionLibrary()
        if not lib.names():
            point_at(self.btn_save_region, self.tr(
                "No saved regions yet. Pick a target (Star, Box, Ellipse or Freehand), then "
                "click Save Region… to store it."))
            return
        if self._doc_wcs_signature(_doc) is None:
            if not self._ensure_plate_solution(_doc, text=self.tr(
                    "Saved regions are placed through the image's plate solution, so loading one "
                    "needs a plate-solved image. This image isn't solved yet.")):
                return
            img, hdr, _doc = self._get_active_image_and_header()
        wcs, _pixscale = _build_wcs_and_pixscale(hdr)

        dlg = _RegionManagerDialog(self, lib)
        if dlg.exec() != QDialog.DialogCode.Accepted or not dlg.selected_name:
            return
        region = lib.get(dlg.selected_name)
        if region is None:
            return

        H, W = np.asarray(img).shape[:2]
        mask, px = mreg.region_to_mask(region, H, W, wcs)
        if np.count_nonzero(mask) < 25:
            QMessageBox.warning(
                self, self.tr("Off-Field"),
                self.tr("The saved region falls outside this image, or covers fewer than 25 "
                        "pixels on it. Check that the active image shows the same part of the sky."))
            return

        self.set_object_mask(mask, geometry={"kind": region.kind, "verts_px": px})
        ctr = (f"RA={region.ra_center:.5f}, Dec={region.dec_center:.5f}"
               if region.ra_center is not None else "")
        self.lbl_info.setText(
            self.tr("Loaded region '{0}' ({1} px). {2}").format(region.name, int(np.count_nonzero(mask)), ctr))

    # --- external wiring (from your ROI tool) ---
    def clear_all(self):
        """
        Clear ALL cached state:
          - in-memory stars + zero points + masks/rects
          - any cached catalog stars stored in the active document metadata
        """
        if QMessageBox.question(
            self, self.tr("Clear All"),
            self.tr("Clear all cached stars, zero points, and regions for this image?"),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        ) != QMessageBox.StandardButton.Yes:
            return        
        # ---- clear in-memory state ----
        self.star_list = []
        self.last_zp = {}

        self.wcs = None
        self.pixscale = None

        self.object_mask = None
        self.background_mask = None

        self.object_rect = QRect()
        self.background_rect = QRect()
        self.object_geometry = None
        self._stars_key = None
        self._zp_key = None
        self._stars_gen += 1

        # UI state
        try:
            self.btn_zp_plot.setEnabled(False)
        except Exception:
            pass
        self._run_state.rearm()
        self._update_roi_preview()        # it kept showing the cleared target

        self.lbl_info.setText(self.tr("Cleared. Pick a target and click Measure to start again."))

        # ---- clear cached metadata on the active document ----
        img, hdr, doc = self._get_active_image_and_header()
        if doc is None:
            return

        # The shared SFCC cache keys (and the MAG_* ones), dropped straight
        # from the metadata: forgetting a cache is no edit, so no Undo step.
        self._cache_star_list(doc, None)


    def show_zp_graphs(self):
            p = self.last_zp.get("plot") if isinstance(self.last_zp, dict) else None
            if not p:
                point_at(self.btn_measure, self.tr(
                    "No zero points yet. Click Measure (or Compute Zero Points under Advanced) "
                    "first."))
                return
            dlg = ZeroPointPlotsDialog(self, p)
            dlg.setWindowFlag(Qt.WindowType.Window, True)
            dlg.setWindowModality(Qt.WindowModality.NonModal)
            dlg.setModal(False)
            dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
            dlg.show()
            dlg.raise_()

    def set_object_mask(self, mask: np.ndarray, geometry=None):
        self.object_mask = mask
        self.object_geometry = geometry
        self._run_state.rearm()           # a new target is something to measure
        self._update_roi_preview()

    def set_background_mask(self, mask: np.ndarray):
        self.background_mask = mask

    def _active_is_rgb(self) -> bool:
        img, _hdr, _doc = self._get_active_image_and_header()
        if img is None:
            return False
        a = np.asarray(img)
        return (a.ndim == 3 and a.shape[2] >= 3)

    def _update_band_controls(self):
        img, _hdr, _doc = self._get_active_image_and_header()
        is_rgb = self._active_is_rgb()

        # band selector only matters for mono
        self.band_combo.setEnabled(not is_rgb)

        if is_rgb:
            self.band_hint.setText(self.tr(
                "Color image: R is calibrated on catalog R, G on V and B on B magnitudes."))
        elif img is not None:
            band = self.band_combo.currentText().strip().upper()
            self.band_hint.setText(self.tr(
                "Mono image: calibrated on catalog {0} (band {1}). Set the band under Advanced: "
                "L and G use V, R uses R, B uses B.").format(
                    _magkey_for_band(band)[0], band))
        else:
            self.band_hint.setText(self.tr(
                "Mapping: L→V, R→R, G→V, B→B (catalog B, V and R magnitudes)."))

    def _doc_image_rgb01_for_display(self) -> np.ndarray:
        """
        Display-only RGB float in [0,1]. Safe for mono too (replicates to RGB).
        DOES NOT affect photometry.
        """
        img, _hdr, _doc = self._get_active_image_and_header()
        if img is None:
            raise ValueError(self.tr(
                "Open an image first (File > Open, or drag a file onto SASpro), then click its "
                "window so it is the active image."))
        a = np.asarray(img)

        # normalize ints
        if a.dtype.kind in "ui":
            mx = float(np.iinfo(a.dtype).max)
            a = a.astype(np.float32) / (mx if mx > 0 else 1.0)
        else:
            a = a.astype(np.float32, copy=False)

        if a.ndim == 2:
            a = np.dstack([a, a, a])
        elif a.ndim == 3:
            if a.shape[2] == 1:
                m = a[..., 0]
                a = np.dstack([m, m, m])
            else:
                a = a[..., :3]
        else:
            raise ValueError(f"Unsupported image shape: {a.shape}")

        # stretch for preview (fast + visible)
        try:
            disp = stretch_color_image(
                a,
                target_median=0.35,
                linked=True,
                normalize=False,
                apply_curves=False,
                curves_boost=0.0,
                blackpoint_sigma=3.5,
                no_black_clip=False,
                hdr_compress=False,
                hdr_amount=0.0,
                hdr_knee=0.75,
                luma_only=False,
                high_range=False,
            )
            return np.clip(disp, 0.0, 1.0).astype(np.float32, copy=False)
        except Exception:
            return np.clip(a, 0.0, 1.0).astype(np.float32, copy=False)

    def _background_robustness_text(self, img_f, obj_mask, hdr, primary_bg_mask):
        if not (getattr(self, "chk_verify_bg", None) and self.chk_verify_bg.isChecked()):
            return ""
        _, pixscale = _build_wcs_and_pixscale(hdr)
        if not (pixscale and pixscale > 0):
            return self.tr("\nBackground robustness: N/A (no pixscale from WCS).\n")

        mode = (self.last_zp.get("mode") or ("mono" if img_f.ndim == 2 else "rgb"))
        try:
            sys_floor = float(self.sys_floor_spin.value())
        except Exception:
            sys_floor = float(getattr(self, "sys_floor_mag", 0.0) or 0.0)

        if mode == "mono":
            zp_sem = self.last_zp.get("sem")
            if zp_sem is None:
                sd = self.last_zp.get("std"); n = int(self.last_zp.get("n") or 0)
                zp_sem = (float(sd) / math.sqrt(n)) if (sd is not None and n > 1) else None
            zp_state = {"ZP": self.last_zp.get("ZP"), "zp_sem": zp_sem}
        else:
            zp_state = {k: self.last_zp.get(k)
                        for k in ("ZP_R", "ZP_G", "ZP_B", "sem_R", "sem_G", "sem_B")}

        H, W = img_f.shape[:2]

        def rect_mask(x, y, w, h):
            m = np.zeros((H, W), dtype=bool)
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(W, x + w), min(H, y + h)
            if x1 > x0 and y1 > y0:
                m[y0:y1, x0:x1] = True
            return m

        px, py, pw, ph = (self.background_rect.x(), self.background_rect.y(),
                          self.background_rect.width(), self.background_rect.height())
        quads = mreg.find_quadrant_backgrounds(
            img_f, box=int(self.bg_box_size.value()), margin=100,
            auto_rect_box=auto_rect_box,
            exclude_rect=(px, py, pw, ph) if not self.background_rect.isNull() else None)

        rows = [("Primary", primary_bg_mask)]
        rows += [(f"Quad {lbl}", rect_mask(x, y, w, h)) for (lbl, x, y, w, h) in quads]
        results = [(lbl, mreg.measure_mu(img_f, obj_mask, bm, pixscale, zp_state, sys_floor, mode))
                   for (lbl, bm) in rows]

        lines = ["", self.tr("Background robustness (object µ vs background placement):")]
        if mode == "mono":
            prim = next((r["mu"] for l, r in results if l == "Primary" and r), None)
            prim3 = next((r["mu_3"] for l, r in results if l == "Primary" and r), None)
            vals = []
            for lbl, r in results:
                mu = r.get("mu") if r else None
                if mu is None:
                    lines.append(f"  {lbl:<12} µ = N/A"); continue
                vals.append(mu)
                if prim is not None and lbl != "Primary":
                    lines.append(f"  {lbl:<12} µ = {mu:.3f}   (Δ {mu - prim:+.3f})")
                else:
                    lines.append(f"  {lbl:<12} µ = {mu:.3f}")
            if len(vals) >= 2 and prim is not None:
                maxdev = max(abs(v - prim) for v in vals)
                spread = max(vals) - min(vals)
                tail = self.tr("   |   Primary total 3σ = ±{0:.3f} mag").format(prim3) if prim3 else ""
                lines.append(self.tr("  Spread (max−min) = {0:.3f} mag{1}").format(spread, tail))
                if prim3:
                    verdict = self.tr("ROBUST") if maxdev <= prim3 else self.tr("SENSITIVE")
                    lines.append(self.tr("  → {0}: max |Δµ| = {1:.3f} mag "
                                         "= {2:.2f}× the 3σ envelope.").format(verdict, maxdev, maxdev / prim3))
        else:
            chan = ["R", "G", "B"]
            for lbl, r in results:
                if not r or r.get("mu") is None:
                    lines.append(f"  {lbl:<12} µ(R,G,B) = N/A"); continue
                s = ", ".join((f"{m:.3f}" if m is not None else "N/A") for m in r["mu"])
                lines.append(f"  {lbl:<12} µ(R,G,B) = {s}")
            prim = next((r for l, r in results if l == "Primary" and r), None)
            if prim and prim.get("mu") is not None:
                pm, p3 = prim["mu"], prim.get("mu_3")
                for c in range(3):
                    cvals = [r["mu"][c] for _, r in results
                             if r and r.get("mu") and r["mu"][c] is not None]
                    if len(cvals) >= 2 and pm[c] is not None:
                        maxdev = max(abs(v - pm[c]) for v in cvals)
                        spread = max(cvals) - min(cvals)
                        env = p3[c] if p3 else None
                        extra = f"  (3σ ±{env:.3f}, {maxdev / env:.2f}×)" if env else ""
                        lines.append(self.tr("  {0}: spread {1:.3f}, max|Δ| {2:.3f}{3}").format(chan[c], spread, maxdev, extra))
        return "\n".join(lines) + "\n"

    def _update_roi_preview(self):
        """
        Show a cropped preview around the current object_mask with a red alpha overlay.
        """
        if self.roi_preview is None:
            return

        img, _hdr, _doc = self._get_active_image_and_header()
        if img is None or self.object_mask is None:
            self.roi_preview.setText(self._empty_preview_text())
            return

        mask = np.asarray(self.object_mask, dtype=bool)
        H, W = np.asarray(img).shape[:2]
        if mask.shape != (H, W):
            # checked before the (full-image) display stretch: this runs on every view switch
            self.roi_preview.setText(self.tr(
                "The target was picked on another image: its size doesn't match the active image. "
                "Click that image's window, or pick the target again on this one."))
            return

        try:
            disp = self._doc_image_rgb01_for_display()
        except Exception:
            self.roi_preview.setText(self.tr("No image."))
            return

        if np.count_nonzero(mask) < 10:
            self.roi_preview.setText(self.tr("ROI too small."))
            return

        # bbox + padding
        ys, xs = np.nonzero(mask)
        pad = int(self.roi_pad.value()) if hasattr(self, "roi_pad") else 20
        x0 = max(0, int(xs.min()) - pad)
        x1 = min(W, int(xs.max()) + pad + 1)
        y0 = max(0, int(ys.min()) - pad)
        y1 = min(H, int(ys.max()) + pad + 1)

        crop = disp[y0:y1, x0:x1, :]
        crop_mask = mask[y0:y1, x0:x1]

        # to 8-bit RGB for QImage
        rgb8 = np.ascontiguousarray((crop * 255.0).clip(0, 255).astype(np.uint8))

        # alpha blend overlay (red)
        alpha = float(self.roi_opacity.value()) if hasattr(self, "roi_opacity") else 0.35
        alpha = max(0.0, min(1.0, alpha))
        if alpha > 0.0:
            base = rgb8.astype(np.float32)
            red = np.array([255.0, 0.0, 0.0], dtype=np.float32)
            m = crop_mask
            base[m] = (1.0 - alpha) * base[m] + alpha * red
            rgb8 = np.ascontiguousarray(base.clip(0, 255).astype(np.uint8))

        h, w = rgb8.shape[:2]
        qimg = QImage(rgb8.data, w, h, rgb8.strides[0], QImage.Format.Format_RGB888)
        pix = QPixmap.fromImage(qimg.copy())  # copy protects against buffer lifetime issues

        # scale to label
        target = self.roi_preview.size()
        pix = pix.scaled(target, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)

        self.roi_preview.setText("")
        self.roi_preview.setPixmap(pix)


    def open_region_picker(self, mode=None):
        """Open the picker on the active image (or bring back the one already
        open on it), in `mode` ("Star (auto)", "Box", "Ellipse", "Freehand")
        when given."""
        img, _hdr, _doc = self._get_active_image_and_header()
        if img is None:
            QMessageBox.warning(self, self.tr("No Image"), self.tr(
                "Open an image first (File > Open, or drag a file onto SASpro), then click its "
                "window so it is the active image."))
            return None

        # reuse a picker that is still open on this image instead of stacking a
        # second one (a name search needs a fresh one: it reads the seed on load)
        old = self._live_picker()
        if old is not None:
            if (getattr(self, "_pending_seed_xy", None) is None
                    and getattr(old, "doc", None) is _doc):
                if mode:
                    old.set_mode(mode)
                old.raise_()
                old.activateWindow()
                return old
            old.close()

        dlg = MagnitudeRegionDialog(parent=self, doc_manager=self.doc_manager)
        # Closed pickers go away (they used to pile up, each still wired to
        # the background-box size). The bg box size has one connection, in
        # _build_ui, that reaches only the open picker.
        dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        if mode and dlg._auto_mask is None:     # a name search has already fitted its star
            dlg.set_mode(mode)
        dlg.show()
        self._picker = dlg
        return dlg


    def set_object_rect(self, rect: QRect):
        self.object_rect = QRect(rect)

    def set_background_rect(self, rect: QRect):
        self.background_rect = QRect(rect)

    # --- internals ---
    def _get_active_image_and_header(self):
        # A run stays on the image it started on, whatever becomes active
        # while it waits for the catalogs.
        doc = self._pinned_doc
        if doc is None:
            doc = self.doc_manager.get_active_document()
        if doc is None:
            return None, None, None
        img = getattr(doc, "image", None)
        meta = getattr(doc, "metadata", {}) or {}
        hdr = meta.get("wcs_header") or meta.get("original_header") or meta.get("header")
        return img, hdr, doc

    def fetch_stars_from_active_doc(self):
        """Catalog stars for the active image, from the list cached on it when
        that still fits its plate solution, else from the catalogs. Returns
        True when there are stars, "retry" when the user asked to try the
        catalogs again, False otherwise."""
        self._update_band_controls()
        img, hdr, doc = self._get_active_image_and_header()
        if img is None:
            QMessageBox.warning(self, self.tr("No Data"), self.tr(
                "Open an image first (File > Open, or drag a file onto SASpro), then click its "
                "window so it is the active image."))
            return False
        if not self._ensure_plate_solution(doc):
            return False
        img, hdr, doc = self._get_active_image_and_header()

        meta = getattr(doc, "metadata", {}) or {}
        cached = meta.get("SFCC_star_list")
        cached_catalog = str(meta.get("SFCC_catalog") or "").strip().upper()

        cached_ok = isinstance(cached, list) and len(cached) > 0
        # A cache holding Gaia XP magnitudes from the pre-2026-12-03 synthesis
        # (V ~1.3 mag too faint) is refetched rather than reused.
        if cached_ok:
            from setiastro.saspro.gaia_xp_photometry import is_stale_xp_star
            if any(is_stale_xp_star(s) for s in cached):
                print("[MagTool] cached Gaia XP magnitudes are from the old "
                      "synthesis; fetching the catalog again")
                cached_ok = False
        # A list cached through another plate solution (re-solved, cropped or
        # resized since) has its stars at the wrong pixels: fetch again.
        if cached_ok and not self._cached_stars_fit_wcs(cached, hdr):
            print("[MagTool] the cached star list doesn't fit this image's plate "
                  "solution; fetching the catalog again")
            cached_ok = False

        # 0) Fast path: any cached stars are always better than re-querying
        #    (and avoids your “APASS empty” and “SIMBAD wedged” scenarios entirely)
        if cached_ok:
            self.star_list = cached
        else:


            # Always augment with SIMBAD (retry-wrapped upstream), even
            # when XP already covered the field — SIMBAD picks up bright
            # saturated stars XP misses and adds identifiers.
            simbad_stars = []
            simbad_reason = ""
            try:
                self.lbl_info.setText(self.tr("Augmenting with SIMBAD (subprocess)…"))
                QApplication.processEvents()
                simbad_stars = self._fetch_simbad_stars_and_cache(img, hdr, doc) or []
                if not simbad_stars:
                    simbad_reason = "SIMBAD returned no stars for this field."
            except Exception as e:
                simbad_stars = []
                simbad_reason = str(e)


            # XP-first tier order: dense-primary + augment. See patcher notes
            # in mag_xp_first.py for the design rationale.
            xp_stars = []
            xp_reason = ""
            try:
                self.lbl_info.setText(self.tr("Loading local Gaia XP library…"))
                QApplication.processEvents()
                xp_stars = self._fetch_local_gaia_stars_and_cache(img, hdr, doc) or []
                if not xp_stars:
                    xp_reason = "No local Gaia matches for this field."
            except Exception as e:
                xp_stars = []
                xp_reason = str(e)



            # Union with 2″ cross-match: XP wins on position/mags, SIMBAD
            # lifts identifiers/sp_type onto XP matches and contributes
            # its own SIMBAD-only stars.
            merged = self._merge_gaia_xp_and_simbad_stars(xp_stars, simbad_stars)
            self.star_list = merged

            # Catalog label reflects what actually contributed.
            if xp_stars and simbad_stars:
                cat_label = "GAIA_XP + SIMBAD"
            elif xp_stars:
                cat_label = "GAIA_XP_LOCAL"
            elif simbad_stars:
                cat_label = "SIMBAD"
            else:
                cat_label = ""

            # Last-resort APASS when the XP+SIMBAD union is too thin for
            # a reliable ensemble ZP. In practice XP alone easily clears
            # this bar; we only get here on a small FOV with no XP library
            # AND SIMBAD failing / empty.
            apass_stars = []
            apass_reason = ""
            if len(merged) < 20:
                try:
                    self.lbl_info.setText(self.tr("Last-resort APASS (VizieR)…"))
                    QApplication.processEvents()
                    apass_stars = self._fetch_apass_stars_and_cache(img, hdr, doc) or []
                    if not apass_stars:
                        apass_reason = ("VizieR returned an empty table for this field "
                                        "(no APASS coverage here, or the field is too small).")
                except Exception as e:
                    apass_stars = []
                    apass_reason = _classify_vizier_error(e)

                if apass_stars:
                    merged = self._merge_gaia_xp_and_simbad_stars(merged, apass_stars)
                    self.star_list = merged
                    cat_label = (cat_label + " + APASS_DR9") if cat_label else "APASS_DR9"

            # Re-write the cache with the merged result. Both per-fetcher
            # writes already happened as side effects; this final write
            # is authoritative and reflects the union.
            if self.star_list:
                self._cache_star_list(doc, self.star_list, cat_label or "Unknown")
            else:
                # Same failure popup as before, updated to reflect the new
                # tier order (XP primary, SIMBAD augment, APASS last-resort).
                self.lbl_info.setText(self.tr("Catalog unavailable — no stars fetched."))
                lines = [
                    self.tr("No catalog stars could be retrieved for this field."),
                    "",
                    self.tr("• Local Gaia XP (primary):  {0}").format(xp_reason or self.tr('not available')),
                    self.tr("• SIMBAD (augment):  {0}").format(simbad_reason or self.tr('failed')),
                    self.tr("• APASS (last-resort):  {0}").format(apass_reason or self.tr('not attempted')),
                    self.tr("• No cached stars were available for this image."),
                    "",
                ]
                all_reasons = (xp_reason + simbad_reason + apass_reason).lower()
                if any(t in all_reasons for t in ("down", "unreachable", "timed out")):
                    lines.append(self.tr(
                        "Online catalogs look like transient outages rather than "
                        "a problem with your image. Try again in a few minutes."))
                else:
                    lines.append(self.tr("Try a wider field or verify the WCS/plate solution."))
                no_lib = ("not installed" in xp_reason.lower()
                          or "no local gaia" in xp_reason.lower())
                if no_lib:
                    lines.append("")
                    lines.append(self.tr(
                        "Tip: install the Gaia XP library — it's now the primary "
                        "catalog source and works fully offline, unaffected by "
                        "VizieR or SIMBAD outages."))
                actions = []
                if no_lib:
                    actions.append(Action(
                        "library", self.tr("Open the Gaia Library"), "recommended",
                        self.tr("Opens the Gaia Library window, where the Gaia XP library is "
                                "downloaded. Then click Measure again.")))
                actions.append(Action(
                    "retry", self.tr("Try Again"), "neutral" if no_lib else "recommended",
                    self.tr("Asks the online catalogs again.")))
                choice = ask_action(self, self.tr("Catalog Unavailable"), "\n".join(lines),
                                    actions, icon="info", cancel_label=self.tr("Close"))
                if choice == "retry":
                    return "retry"
                if choice == "library":
                    act = getattr(self.main_win, "act_gaia_database", None)
                    if act is not None:
                        act.trigger()
                return False
                
        # WCS / pixscale
        self.wcs, self.pixscale = _build_wcs_and_pixscale(hdr)

        n = len(self.star_list or [])
        ps = f"{self.pixscale:.3f} arcsec/px" if self.pixscale else "N/A"
        cat = str((getattr(doc, "metadata", {}) or {}).get("SFCC_catalog") or cached_catalog or "Unknown")

        self.lbl_info.setText(self.tr("Loaded {0} catalog stars ({1}). Pixscale: {2}").format(n, cat, ps))
        # What this list was made for (_stars_valid); a new list means new zero points.
        self._stars_key = self._doc_wcs_signature(doc)
        self._stars_gen += 1
        return bool(self.star_list)

    @staticmethod
    def _cache_star_list(doc, stars, catalog=None):
        """Keep the catalog star list on the image, in its metadata under
        SFCC_star_list / SFCC_catalog (the exoplanet tool reads it too), or
        forget it when `stars` is None. Written into the metadata directly: a
        cache, not an edit, so it adds no Undo step, saves no swap state and
        leaves the image unmodified. A re-solve clears it
        (plate_solver._post_solve_metadata_cleanup), and a list that no
        longer fits the plate solution is fetched again (_cached_stars_fit_wcs)."""
        if doc is None:
            return
        try:
            meta = doc.metadata
            if not isinstance(meta, dict):
                meta = dict(meta or {})
                doc.metadata = meta
            if stars is None:
                for k in ("SFCC_star_list", "SFCC_catalog",
                          "MAG_star_list", "MAG_catalog", "MAG_last_zp"):
                    meta.pop(k, None)
            else:
                meta["SFCC_star_list"] = stars
                meta["SFCC_catalog"] = catalog or "Unknown"
        except Exception as e:
            print("[MagTool] could not keep the star list on the image:", e)

    def _cached_stars_fit_wcs(self, stars, hdr) -> bool:
        """A star list cached on the image was projected through the plate
        solution of the moment: through the current one its RA/Dec must land
        on the stored pixels (median within 1 px)."""
        try:
            wcs, _ps = _build_wcs_and_pixscale(hdr)
            if wcs is None:
                return False
            w2 = wcs.celestial if hasattr(wcs, "celestial") else wcs
            pts = []
            for s in stars[:300]:
                vals = [_unmask_num(s.get(k)) for k in ("ra", "dec", "x", "y")]
                if all(v is not None and np.isfinite(v) for v in vals):
                    pts.append(vals)
            if not pts:
                return False
            a = np.asarray(pts, dtype=np.float64)
            x, y = w2.all_world2pix(a[:, 0], a[:, 1], 0)
            d = np.hypot(np.asarray(x, dtype=np.float64) - a[:, 2],
                         np.asarray(y, dtype=np.float64) - a[:, 3])
            d = d[np.isfinite(d)]
            return bool(d.size and float(np.median(d)) <= 1.0)
        except Exception:
            return False



    def compute_zero_points(self):
        """Detect stars, match them to the catalog stars and fit the zero
        points. Returns True when fitted, "retry" when the image was just
        solved again (its star list is stale: fetch again), False otherwise."""
        self._update_band_controls()
        img, hdr, doc = self._get_active_image_and_header()
        if img is None:
            QMessageBox.warning(self, self.tr("No Data"), self.tr(
                "Open an image first (File > Open, or drag a file onto SASpro), then click its "
                "window so it is the active image."))
            return False
        if not self._ensure_plate_solution(doc):
            return False
        if not self._stars_valid():
            # no list yet, or one made through another plate solution
            got = self.fetch_stars_from_active_doc()
            if got == "retry":
                return "retry"
            if not got:
                return False
        img, hdr, doc = self._get_active_image_and_header()

        img_f = _to_float_image(img)
        if img_f.ndim == 2:
            gray = img_f.astype(np.float32)
        else:
            gray = np.mean(img_f, axis=2).astype(np.float32)
        self.lbl_info.setText(self.tr("Detecting sources with SEP…"))
        QApplication.processEvents()
        sources = _detect_sources(gray, sigma=float(self.sep_sigma.value()))
        if sources.size == 0:
            msg = self.tr("No stars were detected in the image. Lower SEP detect σ, then click "
                          "Measure again.")
            self.lbl_info.setText(msg)
            self._point_at_advanced(self.sep_sigma, msg)
            return False

        # Does the plate solution fit the pixels? The same check SPCC and SSSC
        # run, against the local Gaia library; it offers the re-solve.
        verdict = self._check_plate_solution(sources, hdr)
        if verdict == "retry":
            return "retry"
        if verdict == "stop":
            self.lbl_info.setText(self.tr("Stopped: the plate solution looks wrong."))
            return False

        # --- Auto-size aperture/annulus from scene FWHM ---
        fwhm = _estimate_fwhm_from_sources(sources)
        if fwhm is not None:
            self.lbl_info.setText(
                self.tr("Scene FWHM ≈ {0:.2f} px (median) — per-star apertures will be used for ZP.").format(fwhm)
            )
        else:
            self.lbl_info.setText(self.tr("FWHM estimation failed; per-star radii from SEP axes will still be used."))
        QApplication.processEvents()

        for r in (3.0, 6.0, 12.0, 24.0):
            matches = _match_starlist_to_sources(self.star_list, sources, max_dist_px=r)
            if len(matches) >= 16:
                break

        if not matches:
            choice = ask_action(
                self, self.tr("No Catalog Stars Match"),
                self.tr("None of the {0} catalog stars in this field sit on a star found in the "
                        "image. Most likely the image's plate solution doesn't fit its pixels: it "
                        "was cropped, resized or shifted after it was solved."
                        ).format(len(self.star_list or [])),
                [Action("solve", self.tr("Plate Solve and Retry"), "recommended",
                        self.tr("Solves this image again with the Plate Solver, then fetches the "
                                "catalog stars and fits the zero points again."))],
                details=self.tr(
                    "Likely causes:\n"
                    "• The plate solution (WCS) doesn't match this image's pixels\n"
                    "• The solution is shifted or rotated too far to match\n"
                    "• Too few stars were detected: lower SEP detect σ under Advanced"))
            if choice == "solve" and self._solve_doc(doc):
                return "retry"
            self.lbl_info.setText(self.tr("Stopped: no catalog star matches a star in the image."))
            return False

        # --- warn if match quality is suspiciously low ---
        n_cat = len(self.star_list or [])
        n_m   = len(matches)

        frac_cat = (n_m / max(1, n_cat))

        # Optional: keep SEP count ONLY for informational text (not gating)
        try:
            n_src = int(len(sources))
        except Exception:
            n_src = int(getattr(sources, "size", 0) or 0)
        frac_src = (n_m / max(1, n_src)) if n_src else 0.0

        # thresholds:
        # - if you have a real catalog (>= 20 stars), warn if you match < 15%
        # - always warn if absolute matches are very low (WCS/crop mismatch often gives < ~10-12)
        warn = ((n_cat >= 20) and (frac_cat < 0.15)) or (n_m < 12)

        if warn:
            print(f"[MagTool] low catalog/source match rate: {n_m} of {n_cat} catalog stars "
                  f"({frac_cat * 100:.1f}%), {n_src} SEP sources")
        if warn and verdict == "nolib":
            # Without a local Gaia library the shared check can't judge the
            # solution; the match rate is the hint. With one, it has judged.
            stats = self.tr(
                "Catalog stars: {0}\n"
                "Matched:       {1}\n"
                "Matched/Catalog: {2:.1f}%\n"
                "SEP sources: {3}, Matched/Sources: {4:.1f}% (informational)\n\n"
                "If the image is noisy, raising SEP detect σ (Advanced) reduces non-stellar "
                "detections."
            ).format(n_cat, n_m, frac_cat * 100, n_src, frac_src * 100)
            choice = ask_action(
                self, self.tr("Few Catalog Stars Match"),
                self.tr("Only {0} of the {1} catalog stars in this field sit on a star found in "
                        "the image. The image's plate solution probably doesn't fit its pixels "
                        "(cropped or resized after it was solved), so the zero point may be off."
                        ).format(n_m, n_cat),
                [Action("solve", self.tr("Plate Solve and Retry"), "recommended",
                        self.tr("Solves this image again with the Plate Solver, then fetches the "
                                "catalog stars and fits the zero points again.")),
                 Action("go", self.tr("Continue Anyway"), "risky",
                        self.tr("Fits the zero points on these {0} matches; they may be off."
                                ).format(n_m))],
                details=stats)
            if choice == "solve":
                if self._solve_doc(doc):
                    return "retry"
                return False
            if choice != "go":
                self.lbl_info.setText(self.tr("Stopped: few catalog stars match the image."))
                return False
        self.lbl_info.setText(self.tr("Matched {0} stars. Measuring apertures…").format(len(matches)))
        QApplication.processEvents()
        stats = _nearest_dist_stats(self.star_list, sources)
        print("nearest dist stats:", stats)

        # Crowding heuristic: how many stars have a neighbor inside their
        # background annulus? High fractions (dense fields, globular cores) mean
        # annulus background subtraction is contaminated by neighbor light, which
        # biases faint-end photometry and can bend the ZP relation.
        crowd_frac, n_crowded, n_crowd_total = _crowding_fraction(matches)
        self._last_crowd_note = ""
        if crowd_frac >= 0.25 and n_crowd_total >= 10:
            self._last_crowd_note = self.tr(
                "Dense field: {0:.0f}% of stars "
                "({1}/{2}) have a neighbor inside their "
                "background annulus — ZP and faint-end photometry may be "
                "affected by crowding."
            ).format(crowd_frac * 100, n_crowded, n_crowd_total)

        band = self.band_combo.currentText().strip().upper()

        if img_f.ndim == 2:
            zp = _compute_zero_points_mono(
                matches=matches,
                img_f=img_f,
                band=band,
                clip_sigma=float(self.clip_sigma.value()),
            )
            self.last_zp = {"mode": "mono", **zp}
            self.btn_zp_plot.setEnabled(bool(self.last_zp.get("plot")))

            _crowd = getattr(self, "_last_crowd_note", "")
            self.lbl_info.setText(
                self.tr("Zero point (mono):\n"
                        "  Band={0}  (catalog {1})\n"
                        "  ZP={2} (n={3}, σ={4})").format(zp.get('band'), zp.get('magkey'), zp.get('ZP'),
                                                         zp.get('n'), zp.get('std'))
                + (f"\n\n⚠ {_crowd}" if _crowd else "")
            )
        else:
            zp = _compute_zero_points(
                matches=matches,
                img_f=img_f,
                clip_sigma=float(self.clip_sigma.value()),
            )
            self.last_zp = {"mode": "rgb", **zp}
            self.btn_zp_plot.setEnabled(bool(self.last_zp.get("plot")))

            _crowd = getattr(self, "_last_crowd_note", "")
            self.lbl_info.setText(
                self.tr("Zero points (median ± SEM):\n"
                        "  ZP_R={0} (n={1}, scatter={2}, sem={3})\n"
                        "  ZP_G={4} (n={5}, scatter={6}, sem={7})\n"
                        "  ZP_B={8} (n={9}, scatter={10}, sem={11})").format(
                    zp['ZP_R'], zp['n_R'], zp['std_R'], zp['sem_R'],
                    zp['ZP_G'], zp['n_G'], zp['std_G'], zp['sem_G'],
                    zp['ZP_B'], zp['n_B'], zp['std_B'], zp['sem_B'])
                + (f"\n\n⚠ {_crowd}" if _crowd else "")
            )
        # What these zero points belong to: Measure reuses them while it holds.
        self._remember_zp_key()
        return True

    def _check_plate_solution(self, sources, hdr) -> str:
        """plate_solution_check's "does the plate solution fit?" test (as SPCC
        and SSSC run it): the SEP detections through the WCS against the local
        Gaia library. Returns "ok", "stop", "retry" (solved again: start over)
        or "nolib" (no local library to judge with)."""
        try:
            from setiastro.saspro.gaia_database import get_library
            if not get_library().installed_bands():
                return "nolib"
        except Exception:
            return "nolib"
        try:
            wcs, _ps = _build_wcs_and_pixscale(hdr)
            w2 = wcs.celestial if hasattr(wcs, "celestial") else wcs
            xy = np.column_stack([np.asarray(sources["x"], dtype=np.float64),
                                  np.asarray(sources["y"], dtype=np.float64)])
            sky = np.asarray(w2.all_pix2world(xy, 0), dtype=np.float64)
            sky = sky[np.all(np.isfinite(sky), axis=1)]
        except Exception as e:
            print(f"[{self._PLATE_CHECK_TOOL}] Plate solution check skipped: {e}")
            return "ok"
        if sky.size == 0:
            return "ok"
        from setiastro.saspro.plate_solution_check import check_dialog_plate_solution
        self.lbl_info.setText(self.tr("Checking the plate solution against Gaia…"))
        QApplication.processEvents()
        res = check_dialog_plate_solution(self, sky, tool=self.tr("the Magnitude tool"),
                                          log_tag=self._PLATE_CHECK_TOOL)
        return {"resolved": "retry", "stop": "stop"}.get(res, "ok")

    def measure_object_region(self):
        """Measure the target with the current zero points and show the report
        in the results panel. Returns True when it measured. Without zero
        points it runs the one-click Measure, which makes them first."""
        img, hdr, doc = self._get_active_image_and_header()
        if img is None:
            QMessageBox.warning(self, self.tr("No Data"), self.tr(
                "Open an image first (File > Open, or drag a file onto SASpro), then click its "
                "window so it is the active image."))
            return False
        if not self.last_zp:
            return self.measure()

        img_f = _to_float_image(img)
        H, W = img_f.shape[:2]

        def rect_to_mask(r: QRect) -> Optional[np.ndarray]:
            if r is None or r.isNull():
                return None
            x0 = max(0, int(r.left()))
            y0 = max(0, int(r.top()))
            x1 = min(W, int(r.right()) + 1)
            y1 = min(H, int(r.bottom()) + 1)
            if x1 <= x0 or y1 <= y0:
                return None
            m = np.zeros((H, W), dtype=bool)
            m[y0:y1, x0:x1] = True
            return m

        def sigma_from_mask(img_f: np.ndarray, m: np.ndarray):
            # robust sigma via MAD on masked pixels
            m = np.asarray(m, dtype=bool)
            if m.shape != (H, W):
                return None
            if np.count_nonzero(m) < 25:
                return None

            if img_f.ndim == 2:
                v = img_f[m].astype(np.float64, copy=False)
                med = float(np.median(v))
                mad = float(np.median(np.abs(v - med)))
                sig = 1.4826 * mad
                return sig
            else:
                v = img_f[..., :3][m].reshape(-1, 3).astype(np.float64, copy=False)
                med = np.median(v, axis=0)
                mad = np.median(np.abs(v - med), axis=0)
                sig = 1.4826 * mad
                return sig.astype(float)

        # ---------------- choose object mask ----------------
        obj_mask = self.object_mask
        if obj_mask is None:
            # fallback to rect mode if someone wired it
            obj_mask = rect_to_mask(self.object_rect)

        if obj_mask is None or np.count_nonzero(obj_mask) < 25:
            # no target yet: open the picker and show where to draw
            dlg = self.open_region_picker()
            if dlg is not None:
                point_at(dlg.view, self.tr(
                    "No target yet. Hold the left mouse button and drag over the object on this "
                    "image to outline it (for one star, choose Star (auto) and click it), then "
                    "click Measure."))
            return False
        if obj_mask.shape != (H, W):
            QMessageBox.warning(self, self.tr("Mask Mismatch"), self.tr(
                "The target was outlined on a different image (its size does not match the "
                "active image). Click the window of the image you outlined it on, or pick the "
                "target again on this image."))
            return False

        # ---------------- choose background mask ----------------
        bg_mask = self.background_mask

        if bg_mask is None:
            # if a rect exists, use it
            bg_mask = rect_to_mask(self.background_rect)

        if bg_mask is None:
            # auto-pick a background rect, then convert to mask
            try:
                img_f0 = img_f
                if img_f0.ndim == 2:
                    img_f0 = np.dstack([img_f0] * 3)
                box = int(self.bg_box_size.value()) if hasattr(self, "bg_box_size") else 50

                bx, by, bw, bh = auto_rect_box(img_f0, box=box, margin=100)
                self.background_rect = QRect(int(bx), int(by), int(bw), int(bh))
                bg_mask = rect_to_mask(self.background_rect)
            except Exception:
                bg_mask = None

        if bg_mask is None or np.count_nonzero(bg_mask) < 25:
            QMessageBox.warning(self, self.tr("Background"), self.tr(
                "Could not place a background box. The box is placed automatically at least 100 "
                "pixels inside every edge, so this usually means the image is very small or "
                "tightly cropped."))
            return False
        if bg_mask.shape != (H, W):
            QMessageBox.warning(self, self.tr("Mask Mismatch"), self.tr("Background mask size does not match the active image."))
            return False

        # ---------------- compute sums/areas via masks ----------------
        obj_sum = _mask_sum(img_f, obj_mask)
        bkg_sum = _mask_sum(img_f, bg_mask)

        obj_area = _mask_area(obj_mask)
        bkg_area = _mask_area(bg_mask)
        if obj_area <= 0 or bkg_area <= 0:
            QMessageBox.warning(self, self.tr("Bad Regions"), self.tr("Object or background region has zero area."))
            return False

        # background scaled to object area
        scale = float(obj_area) / max(1.0, float(bkg_area))
        net = obj_sum - (bkg_sum * scale)

        # ---------------- flux uncertainty from background sigma ----------------
        sigma_bg = sigma_from_mask(img_f, bg_mask)
        if sigma_bg is None:
            QMessageBox.warning(self, self.tr("Background"), self.tr("Background stats failed."))
            return False

        if img_f.ndim == 2:
            flux_err = float(sigma_bg) * math.sqrt(float(obj_area))
        else:
            sigma_bg = np.asarray(sigma_bg, dtype=float)          # (3,)
            flux_err = sigma_bg * math.sqrt(float(obj_area))      # (3,)

        mode = (self.last_zp.get("mode") or ("mono" if img_f.ndim == 2 else "rgb"))

        # pixscale / area for surface brightness
        _, pixscale = _build_wcs_and_pixscale(hdr)
        area_asec2 = (float(obj_area) * float(pixscale) * float(pixscale)) if (pixscale and pixscale > 0) else None
        pix_area_asec2 = (float(pixscale) * float(pixscale)) if (pixscale and pixscale > 0) else None

        # background mean flux per pixel (mono: float, rgb: (3,))
        bkg_mean = (bkg_sum / float(bkg_area)) if bkg_area > 0 else None
        # systematic floor (mag) rolled into TOTAL only
        try:
            sys_floor = float(self.sys_floor_spin.value()) if hasattr(self, "sys_floor_spin") else float(getattr(self, "sys_floor_mag", 0.0) or 0.0)
        except Exception:
            sys_floor = float(getattr(self, "sys_floor_mag", 0.0) or 0.0)

        def fmt(x):
            return "N/A" if x is None else f"{x:.3f}"

        def fmt_sci(x):
            try:
                return "N/A" if x is None else f"{float(x):.6g}"
            except Exception:
                return "N/A"

        def total_sigma(stat_mag_err: Optional[float]) -> Optional[float]:
            return _combine_err(stat_mag_err, sys_floor)

        def total_3sigma(stat_mag_err: Optional[float]) -> Optional[float]:
            t = total_sigma(stat_mag_err)
            return None if t is None else (3.0 * float(t))

        # -------- MONO --------
        if img_f.ndim == 2 or mode == "mono":
            ZP = self.last_zp.get("ZP")
            band = self.last_zp.get("band", self.band_combo.currentText().strip().upper())
            magkey = self.last_zp.get("magkey", _magkey_for_band(band))

            # ZP uncertainty: prefer SEM; fallback to std/sqrt(n)
            zp_sem = self.last_zp.get("sem")
            if zp_sem is None:
                sd = self.last_zp.get("std")
                n = int(self.last_zp.get("n") or 0)
                zp_sem = (float(sd) / math.sqrt(n)) if (sd is not None and n > 1) else None

            net_f = float(net)
            m = _mag_from_flux(net_f, ZP)
            mu = _mu_from_flux(net_f, float(area_asec2), ZP) if area_asec2 is not None else None
            mu_bg = None
            if pix_area_asec2 is not None and bkg_mean is not None:
                mu_bg = _mu_from_flux(float(bkg_mean), float(pix_area_asec2), ZP)
            # --- Bortle estimate from background μ (mono uses its own channel; still okay) ---
            bortle_info = None
            if not _is_narrowband_like(hdr):
                bortle_info = _bortle_from_sqm(mu_bg)                
            m_stat = _mag_err_from_flux(net_f, float(flux_err), float(zp_sem)) if (zp_sem is not None) else None
            mu_stat = _mu_err_from_flux(net_f, float(flux_err), float(zp_sem)) if (zp_sem is not None and area_asec2 is not None) else None

            m_3 = total_3sigma(m_stat)
            mu_3 = total_3sigma(mu_stat)

            msg = self.tr(
                "Object region photometry (background-subtracted):\n"
                "  Net flux: {0}   (flux σ: {1})\n"
                "  Object area: {2} px   Background area: {3} px\n"
                "  Systematic floor (included): ±{4:.3f} mag\n\n"
                "Integrated magnitude ({5}, catalog {6}):\n"
                "  m = {7} ± {8}  (total 3σ)\n\n"
            ).format(fmt_sci(net_f), fmt_sci(flux_err), obj_area, bkg_area, sys_floor,
                     band, magkey, fmt(m), fmt(m_3))

            if pix_area_asec2 is not None:
                msg += self.tr("  Background μ (mag/arcsec²): {0}\n").format(fmt(mu_bg))
                if _is_narrowband_like(hdr):
                    msg += self.tr("  Estimated Bortle: N/A (narrowband-like filter detected)\n")
                else:
                    if bortle_info is not None:
                        msg += self.tr("  Estimated Bortle: {0} (μ≈{1:.2f})\n").format(
                            _tr(bortle_info['label']), bortle_info['mu'])
                    else:
                        msg += self.tr("  Estimated Bortle: N/A\n")
            msg += "\n"
            if area_asec2 is not None:
                msg += self.tr(
                    "Surface brightness (mag/arcsec²)  [area={0:.3f} arcsec²]:\n"
                    "  μ = {1} ± {2}  (total 3σ)\n"
                ).format(area_asec2, fmt(mu), fmt(mu_3))
            else:
                msg += self.tr("Surface brightness: N/A (no pixscale from WCS)\n")
            msg += self._background_robustness_text(img_f, obj_mask, hdr, bg_mask)
            self._record_measurement(
                mode="mono",
                mags={"L": m}, merrs={"L": total_sigma(m_stat)},
                merrs_stat={"L": m_stat},
                mono_band=band, hdr=hdr,
            )

            return self._finish_measurement(msg, {
                "mode": "mono", "band": band, "m": m, "m3": m_3, "mu": mu, "mu3": mu_3})

        # -------- RGB --------
        ZP_R = self.last_zp.get("ZP_R")
        ZP_G = self.last_zp.get("ZP_G")
        ZP_B = self.last_zp.get("ZP_B")

        sem_R = self.last_zp.get("sem_R")
        sem_G = self.last_zp.get("sem_G")
        sem_B = self.last_zp.get("sem_B")

        netR, netG, netB = float(net[0]), float(net[1]), float(net[2])
        errR, errG, errB = float(flux_err[0]), float(flux_err[1]), float(flux_err[2])

        mR = _mag_from_flux(netR, ZP_R)
        mG = _mag_from_flux(netG, ZP_G)
        mB = _mag_from_flux(netB, ZP_B)

        mR_stat = _mag_err_from_flux(netR, errR, float(sem_R)) if (sem_R is not None) else None
        mG_stat = _mag_err_from_flux(netG, errG, float(sem_G)) if (sem_G is not None) else None
        mB_stat = _mag_err_from_flux(netB, errB, float(sem_B)) if (sem_B is not None) else None

        mR_3 = total_3sigma(mR_stat)
        mG_3 = total_3sigma(mG_stat)
        mB_3 = total_3sigma(mB_stat)

        mu_bg_R = mu_bg_G = mu_bg_B = None
        if pix_area_asec2 is not None and bkg_mean is not None:
            # bkg_mean is (3,)
            bR, bG, bB = float(bkg_mean[0]), float(bkg_mean[1]), float(bkg_mean[2])
            mu_bg_R = _mu_from_flux(bR, float(pix_area_asec2), ZP_R) if (ZP_R is not None and bR > 0) else None
            mu_bg_G = _mu_from_flux(bG, float(pix_area_asec2), ZP_G) if (ZP_G is not None and bG > 0) else None
            mu_bg_B = _mu_from_flux(bB, float(pix_area_asec2), ZP_B) if (ZP_B is not None and bB > 0) else None


        muR = muG = muB = None
        muR_3 = muG_3 = muB_3 = None

        if area_asec2 is not None:
            A = float(area_asec2)
            muR = _mu_from_flux(netR, A, ZP_R)
            muG = _mu_from_flux(netG, A, ZP_G)
            muB = _mu_from_flux(netB, A, ZP_B)

            muR_stat = _mu_err_from_flux(netR, errR, float(sem_R)) if (sem_R is not None) else None
            muG_stat = _mu_err_from_flux(netG, errG, float(sem_G)) if (sem_G is not None) else None
            muB_stat = _mu_err_from_flux(netB, errB, float(sem_B)) if (sem_B is not None) else None

            muR_3 = total_3sigma(muR_stat)
            muG_3 = total_3sigma(muG_stat)
            muB_3 = total_3sigma(muB_stat)

        # --- Bortle estimate from GREEN channel background μ ---
        bortle_info = None
        if not _is_narrowband_like(hdr):
            bortle_info = _bortle_from_sqm(mu_bg_G)

        msg = self.tr(
            "Object region photometry (background-subtracted):\n"
            "  Net flux (R,G,B): {0}, {1}, {2}\n"
            "  Flux σ   (R,G,B): {3}, {4}, {5}\n"
            "  Object area: {6} px   Background area: {7} px\n"
            "  Systematic floor (included): ±{8:.3f} mag\n\n"
            "Integrated magnitude (total 3σ):\n"
            "  m_R = {9} ± {10}\n"
            "  m_G = {11} ± {12}\n"
            "  m_B = {13} ± {14}\n\n"
        ).format(fmt_sci(netR), fmt_sci(netG), fmt_sci(netB),
                 fmt_sci(errR), fmt_sci(errG), fmt_sci(errB),
                 obj_area, bkg_area, sys_floor,
                 fmt(mR), fmt(mR_3), fmt(mG), fmt(mG_3), fmt(mB), fmt(mB_3))

        if pix_area_asec2 is not None:
            msg += self.tr(
                "Background surface brightness (mag/arcsec²):\n"
                "  μ_bg_R = {0}   μ_bg_G = {1}   μ_bg_B = {2}\n"
            ).format(fmt(mu_bg_R), fmt(mu_bg_G), fmt(mu_bg_B))
            if _is_narrowband_like(hdr):
                msg += self.tr("  Estimated Bortle: N/A (narrowband-like filter detected)\n\n")
            else:
                if bortle_info is not None:
                    msg += self.tr("  Estimated Bortle (from GREEN): {0} (μ≈{1:.2f})\n\n").format(
                        _tr(bortle_info['label']), bortle_info['mu'])
                else:
                    msg += self.tr("  Estimated Bortle (from GREEN): N/A\n\n")


        if area_asec2 is not None:
            msg += self.tr(
                "Surface brightness (mag/arcsec²)  [area={0:.3f} arcsec²] (total 3σ):\n"
                "  μ_R = {1} ± {2}\n"
                "  μ_G = {3} ± {4}\n"
                "  μ_B = {5} ± {6}\n"
            ).format(area_asec2, fmt(muR), fmt(muR_3), fmt(muG), fmt(muG_3), fmt(muB), fmt(muB_3))
        else:
            msg += self.tr("Surface brightness: N/A (no pixscale from WCS)\n")
        msg += self._background_robustness_text(img_f, obj_mask, hdr, bg_mask)
        self._record_measurement(
            mode="rgb",
            mags={"R": mR, "G": mG, "B": mB},
            merrs={"R": total_sigma(mR_stat),
                   "G": total_sigma(mG_stat),
                   "B": total_sigma(mB_stat)},
            merrs_stat={"R": mR_stat, "G": mG_stat, "B": mB_stat},
            hdr=hdr,
        )

        return self._finish_measurement(msg, {
            "mode": "rgb", "m": (mR, mG, mB), "m3": (mR_3, mG_3, mB_3),
            "mu": ((muR, muG, muB) if area_asec2 is not None else None),
            "mu3": (muR_3, muG_3, muB_3)})

    def _merge_gaia_xp_and_simbad_stars(self, primary_stars, augment_stars,
                                        match_arcsec: float = 2.0) -> List[dict]:
        """Union two star lists by spatial cross-match.

        Merge policy:
          * `primary_stars` (typically Gaia XP) is authoritative on
            position and magnitudes — uniform calibration across the
            ensemble matters more for the ZP fit than picking up
            individual measured mags from a different pipeline.
          * `augment_stars` (typically SIMBAD) contributes:
              - its own entries when nothing in `primary` is within
                `match_arcsec` of them (the augment purpose — bright
                saturated stars XP has no source for, well-catalogued
                objects, etc.), and
              - identifier / spectral type / Pickles match values lifted
                onto matched primary entries that lacked them.

        Returns a new list (shallow copies of primary + fresh copies of
        augment-only entries). Never raises — on any error, falls back
        to `primary_stars + augment_stars` concatenation.
        """
        primary_stars = list(primary_stars or [])
        augment_stars = list(augment_stars or [])
        if not primary_stars:
            return list(augment_stars)
        if not augment_stars:
            return list(primary_stars)

        try:
            p_ra  = np.asarray([s.get("ra")  for s in primary_stars], dtype=float)
            p_dec = np.asarray([s.get("dec") for s in primary_stars], dtype=float)
            a_ra  = np.asarray([s.get("ra")  for s in augment_stars], dtype=float)
            a_dec = np.asarray([s.get("dec") for s in augment_stars], dtype=float)

            good_p = np.isfinite(p_ra) & np.isfinite(p_dec)
            good_a = np.isfinite(a_ra) & np.isfinite(a_dec)
            if not np.any(good_p):
                return list(augment_stars)
            if not np.any(good_a):
                return list(primary_stars)

            p_sc = SkyCoord(p_ra[good_p] * u.deg, p_dec[good_p] * u.deg, frame="icrs")
            a_sc = SkyCoord(a_ra[good_a] * u.deg, a_dec[good_a] * u.deg, frame="icrs")
            TOL  = float(match_arcsec) * u.arcsec

            # For each augment star, find the nearest primary star.
            idx_p, sep2d, _ = a_sc.match_to_catalog_sky(p_sc)
            idx_p_arr  = np.atleast_1d(idx_p).ravel()
            sep2d_arr  = np.atleast_1d(sep2d).ravel()

            good_p_idx = np.where(good_p)[0]
            good_a_idx = np.where(good_a)[0]

            # Start from a shallow-copy of primary_stars so we can lift
            # augment fields onto matched entries without mutating the
            # caller's list.
            merged = [dict(s) for s in primary_stars]

            for k, (i_p_local, sp) in enumerate(zip(idx_p_arr, sep2d_arr)):
                a_star = augment_stars[int(good_a_idx[k])]
                if sp <= TOL:
                    p_i = int(good_p_idx[int(i_p_local)])
                    p_entry = merged[p_i]
                    for key in ("main_id", "otype", "sp_clean", "pickles_match"):
                        v = a_star.get(key)
                        if v and not p_entry.get(key):
                            p_entry[key] = v
                else:
                    # Augment-only — the whole point of augmenting.
                    merged.append(dict(a_star))

            return merged
        except Exception as e:
            # Never let a merge failure block Fetch Stars — degrade to
            # simple concatenation (may produce near-duplicates but
            # downstream de-dup will still work).
            try:
                print(f"[DEBUG] star-list merge failed, concatenating: {e}")
            except Exception:
                pass
            return list(primary_stars) + list(augment_stars)

    def _fetch_local_gaia_stars_and_cache(self, img, hdr, doc) -> List[dict]:
        """
        Network-free PRIMARY catalog. Matches field positions to the local Gaia
        XP library and synthesizes Johnson B/V and Cousins R from each star's
        stored XP spectrum (gaia_xp_photometry). Read-only, fully offline.
        Preferred over online catalogs because of density (~220M Gaia DR3 sources
        vs SIMBAD's much smaller subset with real photometry). SIMBAD augments
        this by union (see _merge_gaia_xp_and_simbad_stars).

        Until 2026-12-03 this integrated Gaussian stand-in bands and anchored
        them to a Gaussian G, which left V about 1.3 mag too faint (B 0.6, R
        1.4) with ~0.1 mag scatter against Landolt standards -- and with it
        every magnitude this tool measured. gaia_xp_photometry uses the real
        SASP curves and Vega zero points with Landolt-fitted colour terms
        (0.01-0.015 mag scatter). Each star carries xp_synth so a cache from
        the old synthesis is recognised and refetched.

        It also matched a pixel grid (every min(H,W)/200 px) within 5", which
        found only the stars near a grid point: 51% of the library stars on a
        1.2"/px frame, 19% on a 6248x4168 frame at 1"/px, 3% at 3.5"/px. It
        now reads every library star inside the frame (xp_jkc_in_frame).
        """
        from setiastro.saspro.gaia_database import get_library
        from setiastro.saspro import gaia_xp_photometry as _xpphot

        wcs, _ = _build_wcs_and_pixscale(hdr)
        if wcs is None:
            raise RuntimeError("Could not build WCS for local Gaia query.")
        wcs2 = wcs.celestial if hasattr(wcs, "celestial") else wcs
        H, W = img.shape[:2]

        try:
            lib = get_library()
        except Exception as e:
            raise RuntimeError(f"Local Gaia library unavailable: {e}")
        if not lib or not lib.installed_bands():
            raise RuntimeError("No local Gaia XP library is installed.")

        self.lbl_info.setText(self.tr("Matching field against local Gaia XP library…"))
        QApplication.processEvents()

        def _progress(n):
            self.lbl_info.setText(self.tr(
                "Synthesizing calibrated B/V/R from {0:,} "
                "local Gaia XP spectra…").format(n))
            QApplication.processEvents()

        try:
            field = _xpphot.xp_jkc_in_frame(wcs2, W, H, lib=lib, progress=_progress)
        except Exception as e:
            raise RuntimeError(f"Local Gaia XP query failed: {e}")

        stars = []
        for s in field:
            G_real = s.get("gmag")
            if G_real is None or not np.isfinite(G_real):
                continue
            stars.append({
                "ra": s["ra"], "dec": s["dec"],
                "x": s["x"], "y": s["y"],
                "Bmag": float(s["B"]), "Vmag": float(s["V"]), "Rmag": float(s["R"]),
                "gaia_gmag": float(G_real),
                "gaia_source_id": int(s["source_id"]),
                "xp_synth": _xpphot.XP_SYNTH_VERSION,
                "sp_clean": None, "pickles_match": None,
            })

        if not stars:
            return []

        self._cache_star_list(doc, stars, "GAIA_XP_LOCAL")
        return stars

    def _fetch_apass_stars_and_cache(self, img, hdr, doc) -> List[dict]:
        wcs, _ = _build_wcs_and_pixscale(hdr)
        if wcs is None:
            raise RuntimeError("Could not build WCS for APASS query.")

        wcs2 = wcs.celestial if hasattr(wcs, "celestial") else wcs
        H, W = img.shape[:2]

        # center + radius (same logic as SIMBAD)
        pix = np.array([[W/2, H/2], [0,0], [W,0], [0,H], [W,H]], dtype=float)
        sky = wcs2.all_pix2world(pix, 0)
        center = SkyCoord(sky[0,0]*u.deg, sky[0,1]*u.deg)
        radius = center.separation(SkyCoord(sky[1:,0]*u.deg, sky[1:,1]*u.deg)).max() * 1.05

        self.lbl_info.setText(self.tr("Querying APASS (VizieR)…"))
        QApplication.processEvents()

        # Its own client, on whichever VizieR mirror is answering, failing
        # over between them. This used to set ROW_LIMIT, columns and the
        # timeout on astroquery's SHARED module-level Vizier and query
        # through it: that went to Strasbourg during an outage, and WIMI's
        # deep search (which queries through the same object) then came back
        # with only these columns. The 30 s bound is the one the old code
        # set -- without it a degraded CDS hung this on the GUI thread.
        # Several likely "red" columns are asked for; VizieR ignores unknown
        # ones.
        def _run(host):
            v = cds_health.vizier_client(
                host,
                columns=["RAJ2000", "DEJ2000", "Bmag", "Vmag",
                         "r'mag", "rmag", "Rmag"],
                row_limit=20000, timeout=30)
            return v.query_region(center, radius=radius, catalog="II/336/apass9")

        # An APASS cone over a real field always has stars, so an empty
        # answer means the mirror -- try another one that has them.
        result, _vz_host = cds_health.query_vizier(
            _run, context="magnitude/apass9", timeout=30.0, require_rows=True)
        if not result:
            return []

        tab = result[0]
        cols_lower = {c.strip().lower(): c for c in tab.colnames}

        def pick_col(*cands: str) -> Optional[str]:
            for c in cands:
                k = c.strip().lower()
                if k in cols_lower:
                    return cols_lower[k]
            return None

        ra_col  = pick_col("RAJ2000")
        dec_col = pick_col("DEJ2000")
        b_col   = pick_col("Bmag")
        v_col   = pick_col("Vmag")

        # “Red” in APASS is usually Sloan r′ => r'mag
        r_col   = pick_col("r'mag", "rmag", "Rmag")

        if ra_col is None or dec_col is None:
            raise RuntimeError(f"APASS table missing RA/Dec columns. colnames={tab.colnames}")

        stars = []
        for row in tab:
            ra  = _unmask_num(_row_get(row, ra_col))
            dec = _unmask_num(_row_get(row, dec_col))
            if ra is None or dec is None:
                continue

            try:
                x, y = wcs2.all_world2pix(ra, dec, 0)
            except Exception:
                continue

            if not (0 <= x < W and 0 <= y < H):
                continue

            bmag = _unmask_num(_row_get(row, b_col)) if b_col else None
            vmag = _unmask_num(_row_get(row, v_col)) if v_col else None
            rmag = _unmask_num(_row_get(row, r_col)) if r_col else None  # this is r′ most of the time

            stars.append({
                "ra": float(ra),
                "dec": float(dec),
                "x": float(x),
                "y": float(y),
                "Bmag": bmag,
                "Vmag": vmag,
                # Store APASS r′ as “Rmag” for your tool’s red channel mapping:
                "Rmag": rmag,
                "sp_clean": None,
                "pickles_match": None,
            })

        self._cache_star_list(doc, stars, "APASS_DR9")

        # optional: quick debug to confirm which column you used
        # print("APASS colnames:", tab.colnames, "picked red:", r_col)

        return stars


    def _fetch_simbad_stars_and_cache(self, img, hdr, doc) -> List[dict]:
        """
        Fetch SIMBAD stars using a subprocess worker (prevents GUI hangs when TLS/SSL wedges).
        Produces list of dicts with keys:
        ra, dec, sp_clean, pickles_match, x, y, Bmag, Vmag, Rmag
        Caches into doc.metadata['SFCC_star_list'].
        """
        # ---- build WCS ----
        wcs, _pixscale = _build_wcs_and_pixscale(hdr)
        if wcs is None:
            raise RuntimeError("Could not build 2D WCS from header.")
        wcs2 = wcs.celestial if hasattr(wcs, "celestial") else wcs

        H, W = img.shape[:2]

        # ---- center + corner radius ----
        pix = np.array([[W / 2, H / 2], [0, 0], [W, 0], [0, H], [W, H]], dtype=float)
        try:
            sky = wcs2.all_pix2world(pix, 0)
        except Exception as e:
            raise RuntimeError(f"WCS Conversion Error: {e}")

        center_ra = float(sky[0, 0])
        center_dec = float(sky[0, 1])

        center_sky = SkyCoord(ra=center_ra * u.deg, dec=center_dec * u.deg, frame="icrs")
        corners_sky = SkyCoord(ra=sky[1:, 0] * u.deg, dec=sky[1:, 1] * u.deg, frame="icrs")
        radius = center_sky.separation(corners_sky).max() * 1.05
        radius_deg = float(radius.to_value(u.deg))

        # ---- mirror list ----
        # Sourced from cds_health.MIRRORS (Strasbourg, Harvard, IDIA -- see
        # the measurements there) so the list lives in exactly one place
        # across SFCC, SSSC, WIMI, the exoplanet tool and here. Each attempt
        # starts on the mirror the health probe last found working (see
        # _do_simbad_query), so a Strasbourg outage does not cost a failed
        # query per attempt. Retries + backoff cover transient blips.
        servers = list(cds_health.MIRRORS)
        HARD_TIMEOUT_S = 15.0
        ROW_LIMIT = 10000

        # First-attempt subprocess cap. Kept generous enough for one full
        # 3-mirror rotation with a healthy-but-slow query on the first
        # mirror. Retries shrink this to SUBPROC_TIMEOUT_RETRY_S (see the
        # _do_simbad_query closure below) so the total wait for a genuine
        # outage stays around 90s instead of 5 minutes.
        SUBPROC_TIMEOUT_S       = 25.0
        SUBPROC_TIMEOUT_RETRY_S = 10.0

        # status text (safe; no astroquery here)
        try:
            self.lbl_info.setText(self.tr("Querying SIMBAD (in-process)…"))
            QApplication.processEvents()
        except Exception:
            pass

        # ---- run astroquery in subprocess, with outer retries ----
        # Server rotation still happens inside every attempt (see
        # _simbad_query_worker). This outer loop covers the case where the
        # whole rotation fails together — the classic transient-DNS-blip
        # symptom that used to kill the run after ~9s. Empty results are
        # treated as retry-worthy too (Frank: "empty or bad query should
        # try again anyway"); if all attempts still return empty, we
        # accept that honestly rather than raising.
        # ---- SIMBAD with VizieR mirror fallback ----
        # Try the SIMBAD TAP endpoint first (fast, canonical). If it
        # fails or returns empty, try VizieR's SIMBAD mirror (catalog
        # I/345/simbad) which runs on separate CDS infrastructure. Both
        # inside a single "attempt" of the outer retry loop so
        # transient blips on EITHER path get retry backoff.
        def _do_simbad_query():
            _simbad_err = None
            _payload = None
            # 1) primary: SIMBAD TAP endpoint (in-process astroquery)
            #
            # The cds_health gate here skips ONLY this leg. That distinction
            # matters: VizieR below is separate CDS infrastructure, and the
            # breaker tracks the SIMBAD TAP endpoint specifically. Gating the
            # whole function would throw away a fallback that still works
            # during a SIMBAD-only fault, which is the common case.
            if cds_health.simbad_available():
                try:
                    _payload = _simbad_query_direct(
                        center_ra, center_dec, radius_deg,
                        # the probe's pick first, then the rest in order
                        list(dict.fromkeys((cds_health.current_server(), *servers))),
                        HARD_TIMEOUT_S,
                        ROW_LIMIT,
                    )
                    if list(_payload.get("rows", []) or []):
                        return _payload
                except Exception as e:
                    _simbad_err = e
            else:
                _simbad_err = RuntimeError(cds_health.status_text())

            # 2) fallback: VizieR's SIMBAD mirror (separate infrastructure)
            try:
                _payload = _simbad_via_vizier(
                    center_ra, center_dec, radius_deg,
                    HARD_TIMEOUT_S,
                    ROW_LIMIT,
                )
                if list(_payload.get("rows", []) or []):
                    return _payload
            except Exception as e:
                # Fall through — the outer retry loop gets the primary error
                # if any (more diagnostic), or an empty-result sentinel.
                if _simbad_err is None:
                    _simbad_err = e

            # Both paths failed or returned empty
            if _simbad_err is not None:
                raise _simbad_err
            raise _EmptyCatalogResult(
                "SIMBAD and VizieR SIMBAD mirror both returned no rows"
            )

        def _on_simbad_retry(attempt, wait_s, err):
            try:
                first_line = str(err).splitlines()[0] if str(err) else type(err).__name__
                # Attempt count is derived, not hardcoded: the schedule
                # shrinks when cds_health already knows CDS is down.
                _n = len(_sleeps) + 1
                self.lbl_info.setText(self.tr(
                    "SIMBAD attempt {0}/{1} failed "
                    "({2}) — retrying in {3}s…"
                ).format(attempt, _n, first_line, int(wait_s)))
                QApplication.processEvents()
            except Exception:
                pass

        # Retry budget depends on what we already know. The full
        # (2,4,8,12) schedule is 5 attempts plus 26 s of sleeps, which is
        # right for a transient blip. But if the breaker is already open --
        # because another SASpro tool hit the outage, or because the
        # preflight probe failed -- then CDS is down, and spending 5
        # attempts plus 26 s re-proving that is just dead time in front of
        # the user. One shot at the VizieR fallback is the useful part.
        if cds_health.simbad_available():
            _sleeps = (2, 4, 8, 12)
        else:
            _sleeps = (2,)
            try:
                self.lbl_info.setText(
                    self.tr("{0} — trying VizieR mirror…").format(cds_health.status_text()))
                QApplication.processEvents()
            except Exception:
                pass

        try:
            payload = _retry_with_backoff(
                _do_simbad_query,
                sleeps=_sleeps,
                sleep_fn=non_blocking_sleep,
                on_retry=_on_simbad_retry,
            )
        except _EmptyCatalogResult:
            # All attempts returned empty — treat as an honest empty result
            # so the "no stars in field" case still caches cleanly below.
            payload = {"colnames": [], "rows": []}

        # payload: {"colnames":[...], "rows":[{col: value, ...}, ...]}
        colnames = list(payload.get("colnames", []) or [])
        rows = list(payload.get("rows", []) or [])

        if not rows:
            # cache empty list to avoid re-query spam
            self._cache_star_list(doc, [], "SIMBAD")
            return []

        # ---- helpers for parsing returned dict rows ----
        cols_lower = {str(c).strip().lower(): str(c) for c in colnames}

        def _pick_col(*cands: str) -> Optional[str]:
            for c in cands:
                key = str(c).strip().lower()
                if key in cols_lower:
                    return cols_lower[key]
            return None

        # SIMBAD columns vary depending on field names used/returned
        ra_col  = _pick_col("ra", "ra(d)", "ra_d", "ra_deg")
        dec_col = _pick_col("dec", "dec(d)", "dec_d", "dec_deg")

        # mags
        b_col = _pick_col("b", "flux_b", "flux(b)", "bmag")
        v_col = _pick_col("v", "flux_v", "flux(v)", "vmag")
        r_col = _pick_col("r", "flux_r", "flux(r)", "rmag")

        # spectral type
        sp_col = _pick_col("sp", "sp_type", "sptype", "spectral_type")

        if ra_col is None or dec_col is None:
            raise RuntimeError(f"SIMBAD result missing ra/dec columns. colnames={colnames}")

        def infer_letter(bv: Optional[float]) -> Optional[str]:
            if bv is None or (isinstance(bv, float) and np.isnan(bv)):
                return None
            if bv < 0.00:   return "B"
            if bv < 0.30:   return "A"
            if bv < 0.58:   return "F"
            if bv < 0.81:   return "G"
            if bv < 1.40:   return "K"
            if bv > 1.40:   return "M"
            return None

        def safe_world2pix(ra_deg: float, dec_deg: float):
            try:
                xpix, ypix = wcs2.all_world2pix(ra_deg, dec_deg, 0)
                xpix, ypix = float(xpix), float(ypix)
                if np.isfinite(xpix) and np.isfinite(ypix):
                    return xpix, ypix
                return None
            except NoConvergence as e:
                try:
                    xpix, ypix = e.best_solution
                    xpix, ypix = float(xpix), float(ypix)
                    if np.isfinite(xpix) and np.isfinite(ypix):
                        return xpix, ypix
                except Exception:
                    pass
                return None
            except Exception:
                return None

        # pickles templates (optional)
        pickles_templates = getattr(self, "pickles_templates", None)
        if pickles_templates is None:
            pickles_templates = []
            setattr(self, "pickles_templates", pickles_templates)

        star_list: List[dict] = []

        for row in rows:
            # row is plain dict {colname: value}
            ra_deg  = _unmask_num(row.get(ra_col))
            dec_deg = _unmask_num(row.get(dec_col))
            if ra_deg is None or dec_deg is None:
                continue

            bmag = _unmask_num(row.get(b_col)) if b_col else None
            vmag = _unmask_num(row.get(v_col)) if v_col else None
            rmag = _unmask_num(row.get(r_col)) if r_col else None

            raw_sp = row.get(sp_col) if sp_col else None

            sp_clean = None
            if raw_sp is not None and str(raw_sp).strip():
                sp = str(raw_sp).strip().upper()
                # keep your original filtering
                if not (sp.startswith("SN") or sp.startswith("KA")):
                    sp_clean = sp
            elif (bmag is not None) and (vmag is not None):
                sp_clean = infer_letter(bmag - vmag)

            if not sp_clean:
                continue

            xy = safe_world2pix(float(ra_deg), float(dec_deg))
            if xy is None:
                continue
            xpix, ypix = xy

            if not (0 <= xpix < W and 0 <= ypix < H):
                continue

            best_template = None
            try:
                matches = pickles_match_for_simbad(sp_clean, pickles_templates) if pickles_templates is not None else []
                best_template = matches[0] if matches else None
            except Exception:
                best_template = None

            star_list.append({
                "ra": float(ra_deg),
                "dec": float(dec_deg),
                "sp_clean": sp_clean,
                "pickles_match": best_template,
                "x": float(xpix),
                "y": float(ypix),
                "Bmag": float(bmag) if bmag is not None else None,
                "Vmag": float(vmag) if vmag is not None else None,
                "Rmag": float(rmag) if rmag is not None else None,
            })

        # ---- cache into metadata ----
        self._cache_star_list(doc, list(star_list), "SIMBAD")  # JSON-ish

        return star_list

    def _wcs_or_build(self):
        """The active image's WCS, built from its header now; None when it has
        no celestial solution. (It returned the WCS of the last catalog fetch
        while there was one, which belonged to whatever image was active then:
        Find Star placed a name through another image's plate solution.)"""
        _img, hdr, doc = self._get_active_image_and_header()
        if self._doc_wcs_signature(doc) is None:
            return None
        w, _ps = _build_wcs_and_pixscale(hdr)   # module-level helper
        return w


    def _target_centroid_radec(self):
        """Flux-weighted centroid of the current object mask → (ra_deg, dec_deg),
        or None. Falls back to a stored measurement centroid."""
        img, _hdr, _doc = self._get_active_image_and_header()
        mask = getattr(self, "object_mask", None)
        w = self._wcs_or_build()
        if img is None or mask is None or w is None:
            # fall back to whatever the last measurement stored
            lm = getattr(self, "_last_measurement", None)
            if lm and lm.get("radec"):
                return lm["radec"]
            return None
        cen = aav.flux_weighted_centroid(_to_float_image(img), mask)
        if cen is None:
            return None
        cx, cy = cen
        try:
            world = w.pixel_to_world(cx, cy)
            return float(world.ra.deg), float(world.dec.deg)
        except Exception:
            try:
                ra, dec = w.all_pix2world(cx, cy, 0)
                return float(ra), float(dec)
            except Exception:
                return None
    
    
    def _record_measurement(self, *, mode, mags, merrs, hdr, mono_band=None, merrs_stat=None):
        """Persist the just-computed photometry so it can be identified/exported.
        Called at the tail of measure_object_region."""
        # object coordinates + observation time from the ORIGINAL header (the WCS
        # header from a plate solve often lacks DATE-OBS/EXPOSURE)
        _img, wcs_hdr, doc = self._get_active_image_and_header()
        meta = getattr(doc, "metadata", {}) or {}
        time_hdr = meta.get("original_header") or hdr
    
        radec = self._target_centroid_radec()
        exptime = aav.exptime_from_header(time_hdr)
        jd = aav.obs_jd_from_header(time_hdr, exptime_s=exptime, to_midpoint=True)
        amass = None
        if radec is not None:
            amass = aav.airmass_from_header(time_hdr, radec[0], radec[1])
    
        # AAVSO filter code from the FITS FILTER card. RGB frames map channels to
        # TR/TG/TB directly, so this only drives the mono path — but we capture it
        # for both so a mono sub with a FILTER card needs no prompt.
        filt_raw = None
        for k in ("FILTER", "FILTER1", "FILT", "FILTNAME", "INSFLNAM"):
            val = aav._hget(time_hdr, k)
            if val not in (None, ""):
                filt_raw = str(val)
                break
        f_code, f_conf, _ = aav.filter_to_aavso(filt_raw)
    
        self._last_measurement = {
            "mode": mode,
            "mags": dict(mags),
            "merrs": dict(merrs),
            "merrs_stat": (dict(merrs_stat) if merrs_stat is not None else dict(merrs)),
            "mono_band": mono_band,
            "radec": radec,
            "jd": jd,
            "amass": amass,
            "filter_raw": filt_raw,
            "filter_aavso": f_code,
            "filter_conf": f_conf,
        }
    
    
    def find_star_by_name(self):
        """Resolve a typed name → sky position → pixel, then open the region picker
        positioned on it (auto-fitting if the picker supports a seed)."""
        name = self.txt_find_name.text().strip()
        if not name:
            point_at(self.txt_find_name, self.tr(
                "Type a star name here, then press Enter or click Go to Star."))
            return
        img, _hdr, _doc = self._get_active_image_and_header()
        if img is None:
            QMessageBox.warning(self, self.tr("Find Star"), self.tr(
                "Open an image first (File > Open, or drag a file onto SASpro), then click its "
                "window so it is the active image."))
            return
        w = self._wcs_or_build()
        if w is None:
            if not self._ensure_plate_solution(_doc, text=self.tr(
                    "A name is placed on the image through its plate solution, and this image "
                    "isn't plate-solved yet.")):
                return
            w = self._wcs_or_build()
            if w is None:
                return
        self.lbl_info.setText(self.tr("Resolving '{0}' via SIMBAD…").format(name))
        QApplication.processEvents()
        try:
            radec = aav.resolve_name_to_radec(name)
        except Exception as e:
            QMessageBox.critical(self, self.tr("Find Star"), self.tr("Name resolver failed:\n{0}").format(e))
            return
        if radec is None:
            QMessageBox.information(self, self.tr("Find Star"), self.tr("Could not resolve '{0}'.").format(name))
            return
    
        ra, dec = radec
        img, _hdr, _doc = self._get_active_image_and_header()
        H, W = np.asarray(img).shape[:2]
        try:
            x, y = w.all_world2pix(ra, dec, 0)
            x, y = float(x), float(y)
        except Exception as e:
            QMessageBox.warning(self, self.tr("Find Star"), self.tr("Could not project to pixels:\n{0}").format(e))
            return
        if not (0 <= x < W and 0 <= y < H):
            QMessageBox.information(
                self, self.tr("Find Star"),
                self.tr("'{0}' resolves to RA={1:.5f}, Dec={2:.5f}, which is OUTSIDE this image.").format(name, ra, dec))
            return
    
        self._target_name = name          # remember the user's chosen designation
        # Open the region picker seeded at (x, y). See block 5 for the tiny hook in
        # MagnitudeRegionDialog; if you skip that hook, this still opens the picker
        # and reports the pixel for a manual click.
        self._pending_seed_xy = (x, y)
        self.open_region_picker()
        self.lbl_info.setText(self.tr("'{0}' → pixel ({1:.0f}, {2:.0f}). Auto-fitting star…").format(name, x, y))
    
    
    def identify_target(self):
        """Identify the current target via SIMBAD cone search and resolve a VSX
        designation. Sets self._target_name for AAVSO export."""
        radec = self._target_centroid_radec()
        if radec is None:
            img, _hdr, _doc = self._get_active_image_and_header()
            if img is None:
                QMessageBox.warning(self, self.tr("Identify Target"), self.tr(
                    "Open an image first (File > Open, or drag a file onto SASpro), then click its "
                    "window so it is the active image."))
            elif getattr(self, "object_mask", None) is None:
                point_at(self.pick_row, self.tr(
                    "No target yet. Pick it first (click Star and then the star, or outline the "
                    "object), then click Identify Target… again."))
            elif self._wcs_or_build() is None:
                if self._ensure_plate_solution(_doc, text=self.tr(
                        "The target has no sky position because this image isn't plate-solved "
                        "yet.")) and self._target_centroid_radec() is not None:
                    return self.identify_target()
            else:
                QMessageBox.warning(self, self.tr("Identify Target"), self.tr(
                    "Could not work out the target's sky position. Pick the target again on "
                    "this image, then try again."))
            return
        ra, dec = radec
        self.lbl_info.setText(self.tr("Querying SIMBAD…"))
        QApplication.processEvents()
        try:
            info = aav.identify_object(ra, dec, radius_arcsec=5.0)
        except Exception as e:
            QMessageBox.critical(self, self.tr("SIMBAD Error"), self.tr("Could not reach SIMBAD:\n{0}").format(e))
            return
        if not info or not info.get("main_id"):
            QMessageBox.information(self, self.tr("Identify Target"),
                                self.tr("No SIMBAD object within 5″ of RA={0:.5f}, Dec={1:.5f}.").format(ra, dec))
            return
    
        main_id = info["main_id"]
        vsx = None
        try:
            vsx = aav.resolve_vsx_name(main_id=main_id, ra_deg=ra, dec_deg=dec)
        except Exception:
            vsx = None
    
        star_id = vsx or main_id
        self._target_name = star_id
    
        off = info.get("offset_arcsec")
        vmag = info.get("vmag")
        lines = [
            f"SIMBAD ID:   {main_id}",
            self.tr("Object type: {0}").format(info.get('otype') or 'n/a'),
            f"V mag:       {vmag:.3f}" if vmag is not None else "V mag:       n/a",
            self.tr("Offset:      {0:.2f}″").format(off) if off is not None else self.tr("Offset:      n/a"),
        ]
        if vsx:
            lines.append(self.tr("VSX / AAVSO: {0}   ← will be used as STARID").format(vsx))
        else:
            lines.append(self.tr("VSX / AAVSO: not found (SIMBAD ID will be used as STARID)"))
        QMessageBox.information(self, self.tr("Identify Target"), "\n".join(lines))
    
    
    def _suggest_check_star(self):
        """Suggest a check star: a catalog star of *similar brightness* to the
        target (not the target itself), preferring the brightest within a tight
        magnitude window for good SNR. Returns (kname, kmag) or None."""
        star_list = getattr(self, "star_list", None) or []
        tgt = self._target_centroid_radec()

        # Target brightness reference: the green (≈V) channel, else mono L.
        tgt_mag = None
        lm = getattr(self, "_last_measurement", None)
        if lm:
            mags = lm.get("mags") or {}
            tgt_mag = mags.get("G", mags.get("L"))
            if tgt_mag is not None and not np.isfinite(tgt_mag):
                tgt_mag = None

        # Collect valid, non-target candidates with a known V.
        candidates = []  # (vmag, star)
        for s in star_list:
            v = s.get("Vmag")
            if v is None or not np.isfinite(v):
                continue
            if tgt is not None:
                d = SkyCoord(s["ra"] * u.deg, s["dec"] * u.deg).separation(
                    SkyCoord(tgt[0] * u.deg, tgt[1] * u.deg)).arcsec
                if d < 10.0:      # that's the target itself
                    continue
            candidates.append((float(v), s))
        if not candidates:
            return None
        # Prefer stars the zero-point run measured (detected, matched, inside
        # the frame): only those get a measured KMAG (_measured_check_mags).
        measured = {(round(ra, 6), round(dec, 6))
                    for ra, dec, _f in ((getattr(self, "last_zp", None) or {}).get("star_flux") or [])}
        pool = [c for c in candidates
                if (round(float(c[1]["ra"]), 6), round(float(c[1]["dec"]), 6)) in measured]
        if pool:
            candidates = pool

        if tgt_mag is not None:
            # Similar brightness to target; widen the window until something fits,
            # and within the window favor the brightest (best SNR check).
            chosen = None
            for window in (1.0, 2.0, 3.0, None):
                pool = (candidates if window is None
                        else [c for c in candidates if abs(c[0] - tgt_mag) <= window])
                if pool:
                    chosen = min(pool, key=lambda c: c[0])
                    break
            v, s = chosen
        else:
            # No target magnitude yet → fall back to the brightest available.
            v, s = min(candidates, key=lambda c: c[0])

        try:
            kname, _kv = aav.identify_name_and_vmag(s["ra"], s["dec"])
        except Exception:
            kname = None
        # KNAME allows 20 characters: SIMBAD's name for a faint field star is
        # often "Gaia DR3 <19 digits>", so a long or missing name becomes the
        # star's position label instead.
        if not kname or len(str(kname)) > 20:
            from setiastro.saspro.gaia_xp_photometry import aavso_coord_label
            kname = aavso_coord_label(s["ra"], s["dec"])
        return (kname, float(v), s)

    def _measured_check_mags(self, kstar):
        """The check star standardised through the current zero point, per
        band ({"R","G","B"} or {"L"}), from its aperture flux in that ZP run;
        None when it wasn't among the measured catalog stars. For an ENSEMBLE
        row AAVSO's KMAG is this measured value, not the catalog one -- a
        catalog KMAG always agrees with itself and checks nothing."""
        zp = getattr(self, "last_zp", None) or {}
        rec = zp.get("star_flux") or []
        if not kstar or not rec:
            return None
        try:
            kra, kdec = float(kstar["ra"]), float(kstar["dec"])
        except Exception:
            return None
        cosd = max(1e-6, math.cos(math.radians(kdec)))
        best, best_d = None, 1.0                          # within 1 arcsec
        for ra, dec, f in rec:
            d = math.hypot((ra - kra) * cosd, dec - kdec) * 3600.0
            if d <= best_d:
                best, best_d = f, d
        if best is None:
            return None
        out = {}
        if zp.get("mode") == "mono":
            Z = zp.get("ZP")
            if Z is not None and best[0] > 0:
                out["L"] = float(Z) - 2.5 * math.log10(best[0])
        else:
            for j, ch in enumerate(("R", "G", "B")):
                Z = zp.get(f"ZP_{ch}")
                if Z is not None and j < len(best) and best[j] > 0:
                    out[ch] = float(Z) - 2.5 * math.log10(best[j])
        return out or None

    def _aavso_notes(self, kmeasured):
        """NOTES for the Magnitude tool's AAVSO rows: how the zero point was
        set, from which catalogs, and what KMAG is. No commas (NOTES is
        comma-delimited)."""
        from setiastro.saspro.gaia_xp_photometry import AAVSO_NOTE, xp_catalog_label
        zp = getattr(self, "last_zp", None) or {}
        n_xp, n_other = int(zp.get("n_xp") or 0), int(zp.get("n_other") or 0)
        cats = []
        if n_xp:
            cats.append(f"{n_xp} {xp_catalog_label()}")
        if n_other:
            cats.append(f"{n_other} SIMBAD/APASS DR9")
        bits = ["ensemble ZP = median(catalog + 2.5log10 F)"
                + (f" over {' + '.join(cats)} comps" if cats else "")]
        bits.append("KMAG = check star measured through the same ZP" if kmeasured
                    else "KMAG = check star catalog mag (not among the measured stars)")
        if n_xp:
            bits.append(AAVSO_NOTE)
        return "; ".join(bits).replace(",", ";")
    
    def add_last_measurement_to_batch(self):
        """Turn the last measurement into AAVSO rows and append to the batch."""
        lm = getattr(self, "_last_measurement", None)
        if not lm:
            point_at(self.btn_measure, self.tr(
                "No measurement yet. Click Measure first, then add it to the batch."))
            return
        if lm.get("radec") is None:
            QMessageBox.warning(self, "AAVSO", self.tr(
                "The last measurement has no sky position because the image has no plate solution "
                "(WCS). Plate-solve it with Analysis > Plate Solver, then click Measure again."))
            return
        if lm.get("jd") is None:
            jd, ok = QInputDialog.getDouble(self, self.tr("Observation Date"),
                                            self.tr("No DATE-OBS in header. Enter Julian Date (mid-exposure):"),
                                            decimals=5)
            if not ok:
                return
            lm["jd"] = float(jd)
    
        # STARID: identify if we haven't yet, then confirm — prepopulated with the
        # identified name so it's visible and editable (this is the field the user
        # expects to see filled after Identify Target).
        if not self._target_name:
            self.identify_target()          # sets self._target_name (VSX / SIMBAD id)
        star_id, ok = QInputDialog.getText(
            self, self.tr("Target Name (STARID)"),
            self.tr("AAVSO STARID for this target:"),
            text=(self._target_name or ""),
        )
        if not ok or not star_id.strip():
            return
        star_id = star_id.strip()
        self._target_name = star_id
    
        # Check star (once per batch)
        if self._check_star is None:
            sug = self._suggest_check_star()
            kname = kmag = None
            kstar = None
            if sug is not None:
                kname, kmag, kstar = sug
            kname_in, ok = QInputDialog.getText(
                self, self.tr("Check Star"), self.tr("Check-star designation (KNAME):"),
                text=(kname or ""))
            if not ok or not kname_in.strip():
                return
            kmag_in, ok = QInputDialog.getDouble(
                self, self.tr("Check Star Magnitude"), self.tr("Catalog magnitude for {0}:").format(kname_in.strip()),
                value=float(kmag) if kmag is not None else 0.0, decimals=3)
            if not ok:
                return
            self._check_star = (kname_in.strip(), float(kmag_in), kstar)
        kname, kmag, kstar = self._check_star
    
        amass = lm.get("amass")
        if amass is None:
            amass_in, ok = QInputDialog.getDouble(self, self.tr("Airmass"),
                                                self.tr("No airmass derivable from header. Enter airmass (or Cancel for na):"),
                                                value=1.0, min=1.0, max=40.0, decimals=3)
            amass = float(amass_in) if ok else None
    
        ra, dec = lm["radec"]
        # KMAG: the check star measured in THIS image through the same ZP
        # (what AAVSO defines for ENSEMBLE rows), else its catalog mag.
        kmeas = self._measured_check_mags(kstar)
        if lm["mode"] == "rgb":
            kmags = (dict(kmeas) if kmeas else
                     (aav.check_star_kmags(kstar) if kstar else None))
            rows = aav.build_rgb_rows(
                name=star_id, date_jd=lm["jd"],
                mags=lm["mags"], merrs=lm["merrs_stat"], amass=amass,
                kname=kname, kmag=kmag, kmags=kmags,
                notes=self._aavso_notes(bool(kmeas)),
            )
        else:
            filt = self._resolve_mono_filter(lm)
            if filt is None:
                return
            k_l = (kmeas or {}).get("L")
            rows = aav.build_mono_row(
                name=star_id, date_jd=lm["jd"],
                mag=lm["mags"]["L"], merr=lm["merrs_stat"]["L"], filt=filt,
                amass=amass, kname=kname, kmag=(k_l if k_l is not None else kmag),
                notes=self._aavso_notes(k_l is not None),
            )
    
        for r in rows:
            self._aavso_rows.append((r, ra, dec))
        self._refresh_aavso_button()
        QMessageBox.information(self, "AAVSO",
                            self.tr("Added {0} row(s) for {1}. Batch now has "
                                    "{2} row(s).").format(len(rows), star_id, len(self._aavso_rows)))
    
    
    def _resolve_mono_filter(self, lm):
        """AAVSO filter code for a mono measurement. Auto-fills from the FITS FILTER
        card when the mapping is confident; otherwise prompts with a best guess
        pre-selected. Returns the code, or None if cancelled."""
        code = lm.get("filter_aavso")
        conf = lm.get("filter_conf")
        raw = lm.get("filter_raw")
    
        # Confident header mapping (e.g. FILTER='V', 'Astrodon B', "g'") → no prompt.
        if code and conf == "high":
            return code
    
        choices = ["U", "B", "V", "R", "I", "SG", "SR", "SI", "SZ",
                "CV", "CR", "TG", "TB", "TR", "J", "H", "K"]
        default = code if code in choices else "V"
        if raw:
            prefix = f"FITS FILTER = {raw!r}\n"
        else:
            prefix = self.tr("No FILTER card found in the header.\n")
        if conf == "none" and raw:
            prefix += self.tr("This looks narrowband or non-standard for AAVSO photometry — "
                              "choose the closest valid band, or Cancel.\n")
        filt, ok = QInputDialog.getItem(
            self, self.tr("AAVSO Filter"), prefix + self.tr("AAVSO filter code:"),
            choices, choices.index(default), True)   # editable
        if not ok or not filt.strip():
            return None
        return filt.strip()
    
    
    def _refresh_aavso_button(self):
        n = len(getattr(self, "_aavso_rows", []))
        if hasattr(self, "btn_aavso"):
            self.btn_aavso.setText(self.tr("AAVSO Batch… ({0})").format(n))
            self.btn_aavso.setEnabled(n > 0)
    
    
    def open_aavso_batch(self):
        if not self._aavso_rows:
            point_at(self.btn_add_batch, self.tr(
                "The batch is empty. Measure a star, then click Add Measurement → "
                "AAVSO Batch."))
            return
        dlg = _AavsoBatchDialog(self, self._aavso_rows)
        dlg.exec()
        self._refresh_aavso_button()


def open_magnitude_tool(doc_manager, parent=None) -> MagnitudeToolDialog:
    dlg = MagnitudeToolDialog(doc_manager=doc_manager, parent=parent)
    dlg.show()
    return dlg