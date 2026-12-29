#src/setiastro/saspro/gaia_database.py
#!/usr/bin/env python3
# ======================================================
#   _____      __  _ ___         __           
#  / ___/___  / /_(_)   |  _____/ /__________ 
#  \__ \/ _ \/ __/ / /| | / ___/ __/ ___/ __ \
# ___/ /  __/ /_/ / ___ |(__  ) /_/ /  / /_/ /
#/____/\___/\__/_/_/  |_/____/\__/_/   \____/ 
#  SASpro Gaia Local Library
#
#  gaia_database.py  —  SASpro Gaia DR3 Spectral + Astrometric Libraries
#  Manages bulk-downloaded Gaia DR3 SQLite files, three flavors:
#    - XP spectra   (magnitude-banded, for color calibration)   34,414,104 rows
#    - Astrometry   (magnitude-banded, for plate solving)    1,585,128,120 rows
#    - Neighborhood (<=300 pc extract, for the 3D explorer)
#  Each provides a unified lookup layer:
#    1. Local bulk library (distributed SQLite files)
#    2. Live cache DB   (gaia_xp_cache.sqlite, spectral only)
#    3. Live archive    (fallback, handled by GaiaDownloader, spectral only)
#
#  Written by Franklin Marek
#  www.setiastro.com
# ======================================================
#
# ┌──────────────────────────────────────────────────────────────────────┐
# │  DR4 REBUILD WISHLIST                                                │
# │                                                                      │
# │  Gaia DR4 lands 2 Dec 2026 (~12:00 CET) and REPLACES DR3: new builds │
# │  and installs are DR4. Users who don't upgrade keep their DR3 files, │
# │  and every reader must keep working on them -- a DR4-only column is  │
# │  optional to every consumer, and untagged files are DR3.             │
# └──────────────────────────────────────────────────────────────────────┘
#
#  === WHAT DR4 CHANGES (gathered 2026-11-30, before release: verify) ===
#
#  * Reference epoch J2017.5 (DR3: J2016.0). Rows carry ref_epoch; never
#    assume a constant (gaia_quad_builder propagates per row).
#  * Bulk download: ESA TN GAIA-CZ-TN-ESA-JDB-128 proposes Parquet in ~1788
#    HEALPix "regions" and NO ECSV gaia_source. The CDN is committed for only
#    ~6 months after release -- build (or mirror) inside that window.
#  * gaia_source is a quality-filtered ~2.0B subset; all_source_* hold 2.79B.
#  * source_ids are NOT guaranteed stable across releases (ESA: match DR3 to
#    DR4 via dr3_neighbourhood). Never join files of different releases by id.
#  * XP: xp_continuous_mean_spectrum for 1.8B sources; no sampled-spectrum
#    table listed (see #6).
#
#  === PREP DONE (2026-11-30) ===
#
#  * Every builder stamps metadata `gaia_release`; gaia_release.py reads it
#    (untagged = DR3). The library classes track it per file, the dialog warns
#    on a mixed install, and lookups by an id from another file are pinned to
#    one release (explorer colours/spectra/SIMBAD, get_spectrum_any, SFCC's
#    SIMBAD-id path).
#  * gaia/gaia_ingest.py reads ECSV or Parquet (HTTP-ranged: only our columns
#    cross the wire) through a column map; a missing required column stops the
#    run in the first minute. `gaia_astrometric_builder.py --release DR4
#    --inspect` is the release-day check.
#  * The DR3 astrometric build parsed source_id through float(): ids rounded
#    to multiples of 512/1024, and ~12% of sources lost to INSERT OR REPLACE
#    collisions (18.8% on a dense plane tile). Fixed for DR4 (exact int64). The
#    shipped DR3 astrometric tiers and neighborhood extract keep the rounded
#    ids: match them to XP stars by POSITION, never by source_id.
#
#  === ASTROMETRIC BUILDER (gaia_astrometric_builder.py) ===
#
#  1. CAPTURE `parallax_error`.  [biggest one]  -- builder: DONE (required
#     column). Neighborhood builder + explorer still to switch to
#     parallax_over_error.
#     Currently absent, so we cannot compute parallax_over_error, which is the
#     standard distance-reliability cut. We substitute (a) parallax > 0, (b) a
#     RUWE < 1.4 cut, and (c) a hard 300 pc radius on the neighborhood extract.
#
#     Be clear about what RUWE does and doesn't do: it is a dimensionless
#     goodness-of-fit for the 5-parameter astrometric solution. It flags BAD
#     FITS — unresolved binaries, blends, marginally resolved sources. It does
#     NOT flag a perfectly clean fit whose parallax is simply too small to
#     measure. A single star at 5 kpc can have RUWE = 1.0 and a parallax
#     consistent with zero. That second failure mode is why the radius is
#     capped at 300 pc: at close range the fractional parallax error is small
#     almost regardless, so a tight radius does the work parallax_over_error
#     would otherwise do.
#
#     With parallax_error in hand we can drop the arbitrary radius cap and let
#     each star qualify on its own merit (parallax_over_error > 5, say), which
#     means the Neighborhood Explorer reaches farther *honestly* rather than
#     farther *optimistically*. DR4's longer baseline also tightens parallaxes
#     across the board, so the reachable volume grows twice over.
#
#  2. CAPTURE `bp_rp` (and ideally `phot_bp_mean_mag` / `phot_rp_mean_mag`).
#     -- builder: DONE. Carry into the neighborhood extract still to do; it
#     also removes the explorer's cross-library source_id join entirely.
#     Gaia's color index. One REAL per source. Gives real stellar color for
#     every astrometric source — including the ~80% of the solar neighborhood
#     that has no XP spectrum at all. Would let the 3D explorer color every
#     point by temperature instead of coloring 19% and greying out the rest.
#
#  3. Consider `pmra_error` / `pmdec_error` and `phot_g_mean_flux_over_error`.
#     Cheap to carry, useful for weighting the plate solve.  -- builder: DONE
#     (optional columns). DROPPED from the shipped DR4 tiers (Frank,
#     2026-12-04), with phot_bp/rp_mean_mag (bp_rp is their difference):
#     nothing read them, and they were ~1/3 of the bytes. The band files keep
#     them. ref_epoch ships NULL; readers COALESCE it with metadata ref_epoch.
#
#  === XP SPECTRAL BUILDER (gaia_bulk_builder.py) ===
#
#  4. POPULATE `sources.bp_rp`.  -- builder: DONE (from the gaia_source tile
#     it already downloads). Shipped DR3 files stay NULL.
#     The column exists in the schema and is NULL in every file. Verified with
#     inspect_xp_colour_sources.py across lt8 / 8_10 / 100_105 / 140_141.
#
#  5. POPULATE `synth_phot(source_id, system_key, Sr, Sg, Sb)`.
#     Correction: this one does NOT need DR4 -- the spectra are already in the
#     files, so it can be computed locally (shipping it means re-uploading the
#     XP files or a sidecar).
#     Table exists, is empty everywhere. If we precompute synthetic RGB at
#     build time, star coloring becomes three REAL reads instead of a
#     zlib.decompress + three integrals per star. Today the Neighborhood
#     Explorer integrates the raw 343-point spectrum against the CIE 1931
#     color matching functions at runtime (see spectrum_to_srgb below), which
#     is correct and pretty but caps us at ~20k stars.
#
#     If we populate synth_phot we can color millions of points instantly, and
#     spectrum_to_srgb becomes the *builder's* job rather than the UI's.
#
#  6. Note DR4's XP magnitude limit. DR3 XP spectra stop at G ~= 15 and
#     saturate below G ~= 2.2 (so Sirius, Vega, Alpha Cen, Procyon are all
#     simply absent — a recurring "is this a bug?" question). If DR4 extends
#     either end, the tier boundaries in GROUP_DEFS need revisiting.
#     DR4 update: XP coefficients cover ~1.8B sources (no G~15 ceiling), but
#     no sampled table is listed, so a DR4 library needs GaiaXPy (DR4-aware)
#     to sample the coefficients. The files are sky-partitioned, not
#     magnitude-sorted: even a G<15 subset streams all ~32 TB, or goes through
#     the archive by source_id. A G<17 library would be ~10x today's size.
#     -- BUILT (2026-12-02): gaia/gaia_xp_dr4_builder.py. G < 16 (~75M stars),
#     GaiaXPy 3.0.0 on the 343-point grid, flux only, stored XPH1 (16-bit +
#     per-star scale, gaia_xp_codec; both decoders here and in skychart_engine
#     read DR3 and DR4 blobs). 820 B/star -> ~61 GB vs DR3's 136 GB at G < 15.
#     Input is a columns-only mirror (~1.7 TB, no correlation matrices).
#     -- SHIPPED (2026-12-05): G 4-17 (Frank: G < 17), 154,675,036 spectra,
#     126.8 GB in 43 files on .../setiastro-gaia/dr4/; GROUP_DEFS are DR4.
#     Below G 15 the files keep DR3's names and ranges, so Update swaps each
#     DR3 file for its DR4 namesake. G < 4 is left out (assemble --min-mag 4):
#     against Hipparcos, XP colours there run 0.06-0.7 mag too blue in DR3
#     and DR4 alike (the shipped DR3 files hold G 2.2-4 stars like that).
#
#  === GENERAL ===
#
#  7. Re-derive every n_items in GROUP_DEFS / ASTRO_GROUP_DEFS after the
#     rebuild. They are exact row counts, hardcoded so the UI never has to run
#     COUNT(*) over multi-GB WITHOUT ROWID tables. count_xp_library.py emits a
#     ready-to-paste block; the astrometric splitter prints its own totals.
#     Also the _CUM_G/_CUM_N depth curve below (DR3 counts; it sizes every
#     solver and quad-builder query), and re-run the splitter's --dry-run:
#     DR4 has more rows and 7 more columns, so SPLIT_PLAN file sizes grow.
#     -- astrometric: DONE (2026-12-04): ASTRO_GROUP_DEFS n_items/size_gb
#     and _CUM_N are DR4. XP: DONE (2026-12-05), GROUP_DEFS from the
#     assembled library.
#
#  8. Watch out for np.trapz — REMOVED in NumPy 2.0. We bind np.trapezoid with
#     a fallback. Any new numeric code should do the same.
#
#  9. UI strings say "Gaia DR3" (dialog title, plate solver, tr() status
#     lines) in every translation. Decide: release-neutral now, or retitle
#     at the switch. f-string labels already follow the data's release.
#     -- PARTLY DONE (2026-12-04): the dialog is "Gaia Local Library" (as the
#     menu was), the Help title too; explorer labels follow the release;
#     plate_solver.py's messages name the dialog the same way. About cites
#     the mission, DR3 and DR4 papers. The XP texts are DR4 (2026-12-05).
#
# 10. Live paths stay DR3: GaiaDownloader / SFCC / sky chart query gaiadr3.*,
#     and gaia_xp_cache.sqlite holds DR3 ids (gaia_release.LIVE_ARCHIVE_
#     RELEASE). DR3 remains in the archive, so they keep working; switch them
#     (and that constant) together, or match by position.
#
# 11. DR4 gaia_source leaves parallax / pmra / pmdec NULL for non-single
#     stars (astrometric_params 2015 = acceleration, 2079 = two-body orbit):
#     5.7% of G < 16 stars on the test regions. Their values are in
#     nss_acceleration_astro (1.2 GB) and nss_two_body_orbit (2.7 GB). Merge
#     them into the astrometric build, or nearby binaries drop out of the
#     neighborhood explorer and those stars plate-solve without proper motion.
#
# 12. skychart_engine.xp_colors joins astrometric ids to XP ids by an id
#     window + G check, ignoring release. Pin it once DR3 and DR4 libraries
#     can be installed side by side.
#
# 13. Neighborhood Explorer on the normal tier files (no separate extract).
#     The DR4 band files carry everything it needs, plus radial_velocity for
#     space motion. Filter on parallax > 5 * parallax_error AND
#     unreliable_astrometry = 0 -- the flag is not optional: within 100 pc
#     the parallax cut alone keeps 3.7M stars, with the flag 0.35M (Gaia's
#     100 pc catalogue: ~330k); RUWE < 1.4 alone leaves 0.61M. Plan: a partial
#     index on that condition in each tier file, galactic XYZ in numpy at load.
#     Completeness then follows the installed depth (76% of the 7.2M reliable
#     stars within 300 pc are G < 19); the splitter could copy near stars into
#     the base tier if that matters.
#     -- BUILT (2026-12-04): gaia/gaia_astro_split_tiers.py writes the index
#     (to 1 kpc, 63,001,072 stars); GaiaNeighborhoodLibrary merges the tiers'
#     nearest-first streams. Full DR4: 5.98M reliable stars within 300 pc,
#     59% of them at G < 18. Copying the faint ones into lt15: 228 MB.
#     DR4 also adds phot_variable_flag (0 non-variable, 1 possible,
#     2 variable, NULL n/a) and blended (0 = not blended) for screening
#     comparison / calibration / quad stars.
#
# ======================================================

from __future__ import annotations

import math
import os
import shutil
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.request import urlopen, Request
from urllib.error import URLError, HTTPError

import numpy as np

from setiastro.saspro.gaia_release import (
    describe_releases, fallback_epoch_of_connection, normalize_release,
    release_of_connection,
)
from setiastro.saspro.gaia_xp_codec import decode_flux

from PyQt6.QtCore import (
    Qt, QThread, QStandardPaths, QSettings, QTimer,
    pyqtSignal as _Signal, QCoreApplication, QT_TRANSLATE_NOOP,
)
from PyQt6.QtWidgets import (
    QApplication, QDialog, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QProgressBar, QWidget, QMessageBox, QFileDialog,
    QScrollArea, QFrame, QTabWidget, QTextEdit, QLineEdit, QComboBox,
    QSizePolicy, QRadioButton, QButtonGroup, QSplitter,
    QDoubleSpinBox, QCheckBox, QSlider, QTableWidget, QTableWidgetItem, QMenu,QSpinBox
)
from PyQt6.QtGui import QColor, QFont, QFontMetrics
from PyQt6 import sip

from setiastro.saspro.file_utils import sqlite_uri


def _tr(text: str) -> str:
    return QCoreApplication.translate("GaiaDatabase", text)

# Matplotlib is used ONLY by the spectrum viewer, but importing it here cost
# every CLI plate solve ~99 modules and ~460 ms it never touches. Same
# except-ImportError semantics as the eager probe this replaces -- a real
# import attempt -- just deferred to first use.
_MPL = None   # None = not probed yet | False = unavailable | (Figure, Canvas)


def _mpl():
    """(Figure, FigureCanvas), or None if matplotlib is unavailable."""
    global _MPL
    if _MPL is None:
        try:
            from matplotlib.figure import Figure
            from matplotlib.backends.backend_qtagg import (
                FigureCanvasQTAgg as FigureCanvas)
            import matplotlib
            matplotlib.rcParams["text.usetex"] = False
            _MPL = (Figure, FigureCanvas)
        except ImportError:
            _MPL = False
    return _MPL or None


def __getattr__(name):
    """Keep the old module-level capability flags working for any
    out-of-module reader, without importing matplotlib or pyqtgraph until
    something actually asks."""
    if name == "HAS_MPL":
        return _mpl() is not None
    if name == "HAS_GL":
        return _has_gl()
    if name == "_GL_IMPORT_ERROR":
        return _gl_import_error()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def make_help_button(*args, **kwargs):
    """Deferred shim for help_support.make_help_button.

    help_support -> shortcuts -> the command registry -> the tool/widget
    modules -> matplotlib. This module is imported by the plate-solve CLI,
    which never builds a dialog and must not pay for any of that. The only
    caller is a dialog button row, which is GUI-only by definition.
    """
    from setiastro.saspro.help_support import make_help_button as _real
    return _real(*args, **kwargs)
# 3D Stellar Neighborhood Explorer needs pyqtgraph's OpenGL module, which in
# turn needs PyOpenGL. Both are optional — the tab degrades to a message if
# either is missing (e.g. a headless box, or a frozen build missing the
# OpenGL.platform.* hidden imports).
# Probed on FIRST USE, not at import. pyqtgraph.opengl plus PyOpenGL is about
# 1.2 s and ~200 modules, and this module is on the headless plate-solve path
# (the solver reads the Gaia catalogue from here), where no 3D view is ever
# built. Measured chain: gaia_database -> pyqtgraph.opengl -> pyqtgraph.
#
# find_spec() is NOT a substitute for this probe: the failure mode named above
# is a PyOpenGL *platform* error, which only surfaces on a real import. So the
# probe stays a real import attempt with the same except-Exception semantics,
# just deferred.
_GL = None               # None = not probed yet | False = unavailable | module
_GL_ERROR = ""
_GL_VIEW_CLS = None


def _gl():
    """pyqtgraph.opengl, or None if it or PyOpenGL is unusable."""
    global _GL, _GL_ERROR
    if _GL is None:
        try:
            import pyqtgraph.opengl as _mod
            _GL = _mod
            _GL_ERROR = ""
        except Exception as _e:    # ImportError, or OpenGL platform failures
            _GL = False
            _GL_ERROR = str(_e)
    return _GL or None


def _has_gl() -> bool:
    return _gl() is not None


def _gl_import_error() -> str:
    _gl()                          # make sure _GL_ERROR has been filled in
    return _GL_ERROR


def _pickable_gl_view_cls():
    """The picking-capable GLViewWidget subclass, built on first use.

    The class cannot be defined at module scope: it subclasses
    gl.GLViewWidget, so the base class has to exist at class-creation time,
    which is exactly what we are deferring. _build_pickable_gl_view() below
    creates it once we have `gl` in hand.
    """
    global _GL_VIEW_CLS
    if _GL_VIEW_CLS is None:
        gl = _gl()
        if gl is None:
            return None
        _GL_VIEW_CLS = _build_pickable_gl_view(gl)
    return _GL_VIEW_CLS


# ── Download addresses ─────────────────────────────────────────────────────────
# DR4 files live under dr4/ in both Backblaze buckets; the bucket roots keep
# DR3 for older SASpro builds, which fetch fixed names and would misread DR4
# files (XP: 16-bit XPH1 blobs read as float32; astrometry: NULL ref_epoch).
#
# Tried in order, per file. Cloudflare R2 first (the gaia-dr4 Worker serves
# the R2 bucket saspro-gaia under the same paths): downloads from it cost
# nothing. Then Backblaze, which charges per download and is capped per day
# (a tripped cap answers HTTP 403 for every file), by both its addresses:
# f005 does not resolve on every network (seen on VPN resolvers) while the
# s3 address does. All three send the file's SHA-1, so a download that drops
# on one can finish from another.
LIBRARY_DOWNLOAD_BASES = (
    "https://gaia-dr4.ai5-keys.workers.dev/setiastro-gaia/dr4/",
    "https://f005.backblazeb2.com/file/setiastro-gaia/dr4/",
    "https://s3.us-east-005.backblazeb2.com/setiastro-gaia/dr4/",
)
ASTRO_LIBRARY_DOWNLOAD_BASES = (
    "https://gaia-dr4.ai5-keys.workers.dev/setiastro-astrometry/dr4/",
    "https://f005.backblazeb2.com/file/setiastro-astrometry/dr4/",
    "https://s3.us-east-005.backblazeb2.com/setiastro-astrometry/dr4/",
)
LIBRARY_DOWNLOAD_BASE       = LIBRARY_DOWNLOAD_BASES[0]
ASTRO_LIBRARY_DOWNLOAD_BASE = ASTRO_LIBRARY_DOWNLOAD_BASES[0]

# Precomputed 3D neighborhood extract (built by gaia_neighborhood_builder.py).
# Lives in the astrometric library dir alongside the magnitude tiers, but has
# its own schema (`neighborhood` table with galactic XYZ baked in).
NEIGHBORHOOD_FILENAME = "gaia_neighborhood.sqlite"
NEIGHBORHOOD_MAX_PC   = 300.0     # radius the extract was built with

# Gaia XP wavelength grid (nm) — 343 points, 336–1020 nm, 2 nm step
WL_GRID = np.arange(336, 1022, 2, dtype=np.float32)

# QSettings keys for user-chosen library directories
_SETTINGS_LIBRARY_DIR       = "gaia_library/custom_dir"
_SETTINGS_ASTRO_LIBRARY_DIR = "gaia_astro_library/custom_dir"


# ══════════════════════════════════════════════════════════════════════════════
#  Group definitions
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class GroupDef:
    key:         str
    label:       str
    mag_lo:      Optional[float]
    mag_hi:      Optional[float]
    filenames:   List[str]
    est_size:    str
    est_stars:   str
    description: str
    recommended: bool = False
    warning:     str  = ""
    # Astrometric bands only — unused (None) for spectral groups.
    dec_lo:      Optional[float] = None
    dec_hi:      Optional[float] = None
    # Word used in status text ("spectra" for XP groups, "stars" for astrometric).
    unit_label:  str = QT_TRANSLATE_NOOP("GaiaDatabase", "spectra")
    # Overrides the tab's default table name when counting rows. The
    # neighborhood extract uses a `neighborhood` table, not `stars`.
    table_name:  Optional[str] = None
    # Exact row count for this group, known from the build. When set, the UI
    # displays it directly instead of running COUNT(*) over multi-GB
    # WITHOUT ROWID tables — which is minutes of pointless disk churn to
    # rediscover a number we already have.
    n_items:     Optional[int] = None
    # The Gaia release the download serves. Installed files from another
    # release make the row offer an Update, which replaces them file by file.
    release:     str = "DR3"
    # Download size in GB (GiB, like the "on disk" figures). When set, the
    # size, star count and any warning are formatted at runtime from this and
    # n_items, so a rebuild changes numbers, not translated strings; est_size,
    # est_stars and a warning then hold no numbers ("" / a {0} {1} template).
    size_gb:     Optional[float] = None
    # A file SASpro no longer offers (the DR3 neighborhood extract): its row
    # appears only while the file is on disk, and offers only Remove.
    legacy:      bool = False


def _group_size_text(g: GroupDef) -> str:
    if g.size_gb is None:
        return _tr(g.est_size)
    n = len(g.filenames)
    if g.size_gb < 1.0:                 # the small XP groups: "47 MB", not "0.0 GB"
        return (_tr("{0:.0f} MB  ({1} files)") if n != 1
                else _tr("{0:.0f} MB  (1 file)")).format(g.size_gb * 1024, n)
    return (_tr("{0:.1f} GB  ({1} files)") if n != 1
            else _tr("{0:.1f} GB  (1 file)")).format(g.size_gb, n)


def _group_count_text(g: GroupDef) -> str:
    if g.est_stars or g.n_items is None:
        return _tr(g.est_stars)
    return f"{g.n_items:,} {_tr(g.unit_label)}"


def _group_warning_text(g: GroupDef) -> str:
    if not g.warning:
        return ""
    text = _tr(g.warning)
    return text.format(g.size_gb, len(g.filenames)) if g.size_gb is not None else text


# Gaia DR4, from the assembled library (2026-12-05): 154,675,036 spectra in 43
# files, 126.8 GB (gaia/gaia_xp_dr4_builder.py assemble prints these numbers;
# size_gb is GiB). Below G 15 the files keep DR3's names and G ranges, so each
# DR4 file replaces its DR3 namesake on Update; G 15-17 is new. Stars brighter
# than G 4 are left out (Gaia saturates; their XP colours are wrong).
GROUP_DEFS: List[GroupDef] = [
    GroupDef(
        key="ultra_bright",
        label=QT_TRANSLATE_NOOP("GaiaDatabase", "Ultra-Bright  (G < 8)"),
        mag_lo=None, mag_hi=8.0,
        filenames=["gaia_xp_lt8.sqlite"],
        est_size="", est_stars="",
        description=QT_TRANSLATE_NOOP("GaiaDatabase", "Bright reference stars from G 4 to G 8, tens of thousands of them. "
                    "Brighter stars saturate Gaia's detectors and their XP colours come out "
                    "wrong, so they are left out; Vega, Sirius, Arcturus and Rigel have no XP "
                    "spectrum at all."),
        recommended=True,
        n_items=60708, size_gb=0.0462, release="DR4",
    ),
    GroupDef(
        key="bright",
        label=QT_TRANSLATE_NOOP("GaiaDatabase", "Bright  (G 8–10)"),
        mag_lo=8.0, mag_hi=10.0,
        filenames=["gaia_xp_8_10.sqlite"],
        est_size="", est_stars="",
        description=QT_TRANSLATE_NOOP("GaiaDatabase", "Covers most calibration stars reachable from backyard setups."),
        recommended=True,
        n_items=412810, size_gb=0.314, release="DR4",
    ),
    GroupDef(
        key="medium",
        label=QT_TRANSLATE_NOOP("GaiaDatabase", "Medium  (G 10–12)"),
        mag_lo=10.0, mag_hi=12.0,
        filenames=[
            "gaia_xp_100_105.sqlite",
            "gaia_xp_105_110.sqlite",
            "gaia_xp_110_115.sqlite",
            "gaia_xp_115_120.sqlite",
        ],
        est_size="", est_stars="",
        description=QT_TRANSLATE_NOOP("GaiaDatabase", "Dense coverage — recommended for wide-field and narrowband imaging."),
        recommended=True,
        n_items=2570650, size_gb=1.96, release="DR4",
    ),
    GroupDef(
        key="faint",
        label=QT_TRANSLATE_NOOP("GaiaDatabase", "Faint  (G 12–14)"),
        mag_lo=12.0, mag_hi=14.0,
        filenames=[
            "gaia_xp_120_122.sqlite", "gaia_xp_122_124.sqlite",
            "gaia_xp_124_126.sqlite", "gaia_xp_126_128.sqlite",
            "gaia_xp_128_130.sqlite", "gaia_xp_130_132.sqlite",
            "gaia_xp_132_134.sqlite", "gaia_xp_134_136.sqlite",
            "gaia_xp_136_138.sqlite", "gaia_xp_138_140.sqlite",
        ],
        est_size="", est_stars="",
        description=QT_TRANSLATE_NOOP("GaiaDatabase", "Deep coverage for long-exposure narrowband work."),
        n_items=13558331, size_gb=10.3, release="DR4",
    ),
    GroupDef(
        key="very_faint",
        label=QT_TRANSLATE_NOOP("GaiaDatabase", "Very Faint  (G 14–15)"),
        mag_lo=14.0, mag_hi=15.0,
        filenames=[
            "gaia_xp_140_141.sqlite", "gaia_xp_141_142.sqlite",
            "gaia_xp_142_143.sqlite", "gaia_xp_143_144.sqlite",
            "gaia_xp_144_145.sqlite", "gaia_xp_145_146.sqlite",
            "gaia_xp_146_147.sqlite", "gaia_xp_147_148.sqlite",
            "gaia_xp_148_149.sqlite", "gaia_xp_149_150.sqlite",
        ],
        est_size="", est_stars="",
        description=QT_TRANSLATE_NOOP("GaiaDatabase", "Very deep coverage for long-exposure narrowband work."),
        n_items=19754695, size_gb=15.1, release="DR4",
    ),
    GroupDef(
        key="extreme",
        label=QT_TRANSLATE_NOOP("GaiaDatabase", "Extreme  (G 15–16)"),
        mag_lo=15.0, mag_hi=16.0,
        filenames=[
            "gaia_xp_150_152.sqlite", "gaia_xp_152_154.sqlite",
            "gaia_xp_154_155.sqlite", "gaia_xp_155_156.sqlite",
            "gaia_xp_156_158.sqlite", "gaia_xp_158_159.sqlite",
            "gaia_xp_159_160.sqlite",
        ],
        est_size="", est_stars="",
        description=QT_TRANSLATE_NOOP("GaiaDatabase", "For long focal lengths and large apertures, where a narrow field holds "
                    "few brighter stars. New with Gaia DR4."),
        warning=QT_TRANSLATE_NOOP("GaiaDatabase", "Large download — about {0:.0f} GB across {1} files."),
        n_items=40362045, size_gb=30.8, release="DR4",
    ),
    GroupDef(
        key="max_depth",
        label=QT_TRANSLATE_NOOP("GaiaDatabase", "Maximum Depth  (G 16–17)"),
        mag_lo=16.0, mag_hi=17.0,
        filenames=[
            "gaia_xp_160_161.sqlite", "gaia_xp_161_162.sqlite",
            "gaia_xp_162_163.sqlite", "gaia_xp_163_164.sqlite",
            "gaia_xp_164_165.sqlite", "gaia_xp_165_166.sqlite",
            "gaia_xp_166_167.sqlite", "gaia_xp_167_168.sqlite",
            "gaia_xp_168_169.sqlite", "gaia_xp_169_170.sqlite",
        ],
        est_size="", est_stars="",
        description=QT_TRANSLATE_NOOP("GaiaDatabase", "The library's faint limit, for large apertures on narrow fields. XP "
                    "spectra this faint are noisy. New with Gaia DR4."),
        warning=QT_TRANSLATE_NOOP("GaiaDatabase", "Very large download — about {0:.0f} GB across {1} files."),
        n_items=77955797, size_gb=59.6, release="DR4",
    ),
]

_FILENAME_TO_GROUP: Dict[str, str] = {
    fn: g.key for g in GROUP_DEFS for fn in g.filenames
}


# ── Astrometric magnitude tiers ──────────────────────────────────────────────
# Matches gaia/gaia_astro_split_tiers.py's SPLIT_PLAN exactly: 41 physical
# files, grouped here into 5 user-facing tiers at clean magnitude boundaries so
# the UI reuses the same "one tier = many files, one Install downloads them all"
# pattern the Spectrum Library tab already uses for its faint tiers.
#
# Gaia DR4, from the completed split (2026-12-04): 2,000,033,276 rows, 240.6 GB
# (U:\GaiaDR4\astro_dr4_groupdefs.py prints this block's numbers). Same file
# names as DR3, so each DR4 file replaces its DR3 namesake on Update. The
# Bright group's gaia_astro_lt15.sqlite also carries the faint nearby stars
# (near_faint) that make the Neighborhood Explorer complete to 300 pc.

def _astro_filenames(lo: float, hi: float, step: float) -> List[str]:
    """
    Generate gaia_astro_<lo*10>_<hi*10>.sqlite filenames for a magnitude
    range, matching gaia_astro_split_bands.py's _make_splits/_filename
    naming exactly — never hand-type these, a mismatch breaks file lookup.
    """
    edges = [round(lo + i * step, 4) for i in range(int(round((hi - lo) / step)) + 1)]
    edges[0]  = lo
    edges[-1] = hi
    return [
        f"gaia_astro_{int(round(a * 10))}_{int(round(b * 10))}.sqlite"
        for a, b in zip(edges[:-1], edges[1:])
    ]


ASTRO_GROUP_DEFS: List[GroupDef] = [
    GroupDef(
        key="astro_bright",
        label=QT_TRANSLATE_NOOP("GaiaDatabase", "Bright  (G < 17)"),
        mag_lo=None, mag_hi=17.0,
        filenames=(
            ["gaia_astro_lt15.sqlite", "gaia_astro_150_160.sqlite"]
            + _astro_filenames(16.0, 17.0, 0.5)
        ),
        est_size="", est_stars="",
        description=QT_TRANSLATE_NOOP("GaiaDatabase", "Bright astrometric anchors — enough for most wide-field plate solves. "
                    "Also holds the nearby stars for the Neighborhood Explorer, complete to 300 pc."),
        recommended=True,
        unit_label=QT_TRANSLATE_NOOP("GaiaDatabase", "stars"),
        n_items=156471180, size_gb=22.7, release="DR4",
    ),
    GroupDef(
        key="astro_faint",
        label=QT_TRANSLATE_NOOP("GaiaDatabase", "Faint  (G 17–18)"),
        mag_lo=17.0, mag_hi=18.0,
        filenames=_astro_filenames(17.0, 18.0, 0.2),
        est_size="", est_stars="",
        description=QT_TRANSLATE_NOOP("GaiaDatabase", "Dense coverage for typical narrow-field solves and fainter guide stars."),
        recommended=True,
        unit_label=QT_TRANSLATE_NOOP("GaiaDatabase", "stars"),
        n_items=146142322, size_gb=18.3, release="DR4",
    ),
    GroupDef(
        key="astro_very_faint",
        label=QT_TRANSLATE_NOOP("GaiaDatabase", "Very Faint  (G 18–19)"),
        mag_lo=18.0, mag_hi=19.0,
        filenames=_astro_filenames(18.0, 19.0, 0.1),
        est_size="", est_stars="",
        description=QT_TRANSLATE_NOOP("GaiaDatabase", "For deep, narrow-field solves needing very dense star fields."),
        warning=QT_TRANSLATE_NOOP("GaiaDatabase", "Large download — about {0:.0f} GB across {1} files."),
        unit_label=QT_TRANSLATE_NOOP("GaiaDatabase", "stars"),
        n_items=271180132, size_gb=33.6, release="DR4",
    ),
    GroupDef(
        key="astro_extreme",
        label=QT_TRANSLATE_NOOP("GaiaDatabase", "Extreme  (G 19–20)"),
        mag_lo=19.0, mag_hi=20.0,
        filenames=_astro_filenames(19.0, 20.0, 0.1),
        est_size="", est_stars="",
        description=QT_TRANSLATE_NOOP("GaiaDatabase", "Rarely needed — extremely deep solving fields only."),
        warning=QT_TRANSLATE_NOOP("GaiaDatabase", "Very large download — about {0:.0f} GB across {1} files."),
        unit_label=QT_TRANSLATE_NOOP("GaiaDatabase", "stars"),
        n_items=495286611, size_gb=60.4, release="DR4",
    ),
    GroupDef(
        key="astro_max_depth",
        label=QT_TRANSLATE_NOOP("GaiaDatabase", "Maximum Depth  (G ≥ 20)"),
        mag_lo=20.0, mag_hi=None,
        filenames=_astro_filenames(20.0, 21.0, 0.1) + [
            "gaia_astro_210_213.sqlite", "gaia_astro_gt213.sqlite",
        ],
        est_size="", est_stars="",
        description=QT_TRANSLATE_NOOP("GaiaDatabase", "Full Gaia depth — the practical faint limit of the catalog."),
        warning=QT_TRANSLATE_NOOP("GaiaDatabase", "Very large download — about {0:.0f} GB across {1} files."),
        unit_label=QT_TRANSLATE_NOOP("GaiaDatabase", "stars"),
        n_items=930953031, size_gb=105.6, release="DR4",
    ),
]

# Files SASpro no longer offers but may find installed. Shown only while on
# disk, with Remove only (GroupDef.legacy). The DR3 neighborhood extract still
# drives the Neighborhood Explorer until a DR4 tier is installed.
LEGACY_ASTRO_GROUP_DEFS: List[GroupDef] = [
    GroupDef(
        key="astro_neighborhood",
        label=QT_TRANSLATE_NOOP("GaiaDatabase", "Stellar Neighborhood  (within 300 pc)"),
        mag_lo=None, mag_hi=None,
        filenames=[NEIGHBORHOOD_FILENAME],
        est_size=QT_TRANSLATE_NOOP("GaiaDatabase", "~2.5 GB  (1 file)"),
        est_stars=QT_TRANSLATE_NOOP("GaiaDatabase", "14,708,327 stars"),
        description=QT_TRANSLATE_NOOP("GaiaDatabase", "The Gaia DR3 neighborhood file. The Neighborhood Explorer uses it only "
                    "until a Gaia DR4 Bright group is installed, which carries the nearby stars "
                    "itself; after that it can be removed."),
        unit_label=QT_TRANSLATE_NOOP("GaiaDatabase", "stars"),
        table_name="neighborhood",
        n_items=14708327,
        legacy=True,
    ),
]

_ASTRO_FILENAME_TO_GROUP: Dict[str, str] = {
    fn: g.key for g in ASTRO_GROUP_DEFS + LEGACY_ASTRO_GROUP_DEFS for fn in g.filenames
}


# ══════════════════════════════════════════════════════════════════════════════
#  How deep to query  (one curve, shared by the solver and the quad builder)
# ══════════════════════════════════════════════════════════════════════════════

ALL_SKY_DEG2 = 41252.96

# Cumulative Gaia DR4 source counts, all-sky, by G limit (G < knot), from the
# DR4 build's 0.1-mag histogram; kept as a small table because the counts are
# fixed facts about the release, not something to recompute. DR3 had 10-15%
# fewer at each knot (139,482,635 at G 17): about 0.08 mag in the limit this
# curve picks, so a DR3 library is served by it as well.
#
# The curve is interpolated in log10(N) against G, which is the space it is
# nearly straight in -- counts rise roughly a factor of 4 per magnitude, so
# interpolating N directly would be badly wrong between the knots.
_CUM_G = np.array([8.0, 10.0, 12.0, 14.0, 15.0, 17.0, 18.0, 19.0, 20.0, 21.0])
_CUM_N = np.array([61_429, 474_739, 3_052_326, 16_765_990, 36_699_809,
                   156_471_180, 302_613_502, 573_793_634, 1_069_080_245,
                   1_833_624_207], dtype=float)
_CUM_LOG_N = np.log10(_CUM_N)


def expected_star_count(area_deg2: float, gmax: float) -> float:
    """Roughly how many Gaia DR3 sources lie in `area_deg2` down to G <= gmax."""
    allsky = 10.0 ** float(np.interp(float(gmax), _CUM_G, _CUM_LOG_N))
    return max(0.0, float(area_deg2)) * allsky / ALL_SKY_DEG2


def expected_allsky_count(gmax: float) -> int:
    """All-sky source count down to G <= gmax. Used for build progress."""
    return int(10.0 ** float(np.interp(float(gmax), _CUM_G, _CUM_LOG_N)))


def mag_limit_for_field(area_deg2: float,
                        target_stars: int = 4000,
                        installed_depth: Optional[float] = None,
                        g_floor: float = 8.0,
                        g_ceiling: float = 21.0) -> float:
    """
    The faintest G worth querying for a field of this area.

    A plate solve needs a few thousand catalogue stars; it does not need every
    star in the sky that happens to lie inside the field. Those two quantities
    diverge violently with field size -- a 12.6 x 8.2 degree frame holds about
    1.2 MILLION Gaia sources at full depth, and the matcher downstream uses at
    most a thousand of them. Everything else is fetched, sorted, projected to
    pixels and then thrown away, once per search centre tried.

    Inverting the count curve fixes that at its root. Because the limit scales
    with area, the number of ROWS RETURNED stays near-constant whatever the
    field size, which makes the query cost independent of how wide the frame
    is. A narrow deep field still gets faint stars, because at a tenth of a
    square degree it takes G ~ 18 to find a few thousand of them.

    Over-fetching is not merely slow, either: the blind verifier's log-odds
    gain goes as 1/N_catalogue, so extra faint stars that no detection will
    ever match actively dilute the evidence for a correct solution.

    `installed_depth` clamps the answer to what the user actually has on disk,
    so this never asks for a magnitude band that was never downloaded.
    """
    area = max(float(area_deg2), 1e-9)
    want = max(int(target_stars), 1)
    # Density needed, expressed as the all-sky count that would produce it.
    want_allsky = (want / area) * ALL_SKY_DEG2
    g = float(np.interp(np.log10(max(want_allsky, 1.0)),
                        _CUM_LOG_N, _CUM_G))
    # The floor matters: for a very wide field the arithmetic asks for
    # something brighter than G=8, and there is no reason to go shallower than
    # the brightest tier everyone already has.
    g = max(g_floor, min(g, g_ceiling))
    if installed_depth is not None and installed_depth > 0:
        g = min(g, float(installed_depth))
    return g


def field_area_deg2(ra_lo: float, ra_hi: float,
                    dec_lo: float, dec_hi: float) -> float:
    """
    Solid angle of a RA/Dec box, in square degrees.

    The cos(dec) factor is integrated rather than taken at the centre, which
    matters for exactly the wide fields this is used on -- and near a pole a
    centre-value approximation can be out by a large factor.
    """
    import math as _m
    d_lo, d_hi = sorted((float(dec_lo), float(dec_hi)))
    d_lo = max(d_lo, -90.0)
    d_hi = min(d_hi, 90.0)
    dra = (float(ra_hi) - float(ra_lo)) % 360.0
    if dra == 0.0:
        dra = 360.0
    band = _m.degrees(_m.sin(_m.radians(d_hi)) - _m.sin(_m.radians(d_lo)))
    return abs(dra * band)


# ══════════════════════════════════════════════════════════════════════════════
#  Library directories  (each respects its own user override in QSettings)
# ══════════════════════════════════════════════════════════════════════════════

def _default_library_dir() -> Path:
    base = Path(QStandardPaths.writableLocation(
        QStandardPaths.StandardLocation.AppDataLocation))
    d = base / "gaia_library"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_library_dir() -> Path:
    """
    Returns the active spectral-library directory.
    Checks QSettings for a user override; falls back to the default
    AppData location if none is set or the stored path no longer exists.
    """
    s = QSettings()
    custom = s.value(_SETTINGS_LIBRARY_DIR, "", type=str)
    if custom:
        p = Path(custom)
        try:
            p.mkdir(parents=True, exist_ok=True)
            return p
        except Exception:
            pass   # fall through to default
    return _default_library_dir()


def set_library_dir(path: Path):
    """Persist a user-chosen spectral-library directory to QSettings."""
    QSettings().setValue(_SETTINGS_LIBRARY_DIR, str(path))


def clear_library_dir_override():
    """Reset the spectral library to the default AppData location."""
    QSettings().remove(_SETTINGS_LIBRARY_DIR)


def _default_astro_library_dir() -> Path:
    base = Path(QStandardPaths.writableLocation(
        QStandardPaths.StandardLocation.AppDataLocation))
    d = base / "gaia_astro_library"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_astro_library_dir() -> Path:
    """Returns the active astrometric-library directory (mirrors get_library_dir())."""
    s = QSettings()
    custom = s.value(_SETTINGS_ASTRO_LIBRARY_DIR, "", type=str)
    if custom:
        p = Path(custom)
        try:
            p.mkdir(parents=True, exist_ok=True)
            return p
        except Exception:
            pass
    return _default_astro_library_dir()


def set_astro_library_dir(path: Path):
    """Persist a user-chosen astrometric-library directory to QSettings."""
    QSettings().setValue(_SETTINGS_ASTRO_LIBRARY_DIR, str(path))


def clear_astro_library_dir_override():
    """Reset the astrometric library to the default AppData location."""
    QSettings().remove(_SETTINGS_ASTRO_LIBRARY_DIR)


# ══════════════════════════════════════════════════════════════════════════════
#  Spectral data layer  (unchanged)
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class CalibratedSpectrum:
    source_id:   int
    wavelengths: np.ndarray
    flux:        np.ndarray
    flux_error:  Optional[np.ndarray] = None

    def get_flux_at(self, wavelength_nm: float) -> float:
        return float(np.interp(wavelength_nm, self.wavelengths, self.flux))


def _decompress(data: bytes) -> np.ndarray:
    # DR3 float32 or DR4 XPH1 (16-bit + scale); see gaia_xp_codec.
    return decode_flux(data)


@dataclass
class GroupStatus:
    group:        GroupDef
    installed:    List[str]
    missing:      List[str]
    total_mb:     float
    # Row count for whatever table this group's kind uses ("spectra" or
    # "stars") — field name kept for backward compatibility, just holds
    # whichever count applies.
    total_spectra: int
    # Installed files from a release other than group.release (an Update
    # replaces them), and the releases they are.
    outdated:     List[str] = field(default_factory=list)
    outdated_releases: List[str] = field(default_factory=list)

    @property
    def fully_installed(self) -> bool:
        return len(self.missing) == 0

    @property
    def needs_update(self) -> bool:
        return bool(self.outdated)

    @property
    def partially_installed(self) -> bool:
        return bool(self.installed) and bool(self.missing)

    @property
    def not_installed(self) -> bool:
        return not self.installed


class _ReleaseTracking:
    """
    Which Gaia data release each open library file holds (gaia_release.py).

    A library mid-upgrade can hold DR3 and DR4 tiers side by side. Every tool
    keeps working on that, because each file is self-consistent, but stars near
    a tier edge can appear twice or not at all (magnitudes move between
    releases), and a source_id means different stars in different releases. So
    the mix is reported, and lookups by source_id can be pinned to one release.
    """

    _connections: Dict[str, sqlite3.Connection]
    _releases: Dict[str, str]

    def _note_release(self, fname: str, conn: sqlite3.Connection):
        self._releases[fname] = release_of_connection(conn)

    def release_of(self, fname: str) -> Optional[str]:
        return self._releases.get(fname)

    def release_counts(self) -> Dict[str, int]:
        """{'DR3': n_files, 'DR4': m_files} over the open files."""
        out: Dict[str, int] = {}
        for fname in self._connections:
            rel = self._releases.get(fname)
            if rel:
                out[rel] = out.get(rel, 0) + 1
        return out

    def release(self) -> Optional[str]:
        """The one release every open file holds; None if mixed or empty."""
        counts = self.release_counts()
        return next(iter(counts)) if len(counts) == 1 else None

    def is_mixed(self) -> bool:
        return len(self.release_counts()) > 1

    def _conns_for(self, release: Optional[str]):
        """Open connections, limited to `release` when one is given."""
        if release is None:
            return list(self._connections.values())
        return [c for f, c in self._connections.items()
                if self._releases.get(f) == release]

    def _report_mix(self, label: str):
        counts = self.release_counts()
        if len(counts) > 1:
            print(f"[{label}] mixed Gaia releases installed: "
                  f"{describe_releases(counts)}")


class GaiaBulkLibrary(_ReleaseTracking):
    def __init__(self, library_dir: Optional[Path] = None):
        self._dir = library_dir or get_library_dir()
        self._connections: Dict[str, sqlite3.Connection] = {}
        self._releases: Dict[str, str] = {}
        self._open_installed()

    def _open_installed(self):
        _apply_pending_updates(self._dir, "gaia_xp_*.sqlite")
        for path in sorted(self._dir.glob("gaia_xp_*.sqlite")):
            fname = path.name
            if fname not in self._connections:
                try:
                    conn = sqlite3.connect(str(path), check_same_thread=False)
                    conn.execute("PRAGMA query_only = ON;")
                    self._connections[fname] = conn
                    self._note_release(fname, conn)
                except Exception as e:
                    print(f"[GaiaBulkLibrary] Could not open {fname}: {e}")
        self._report_mix("GaiaBulkLibrary")

    def refresh(self):
        self._dir = get_library_dir()
        self._open_installed()

    def close(self):
        for conn in self._connections.values():
            try:
                conn.close()
            except Exception:
                pass
        self._connections.clear()
        self._releases.clear()

    def get_spectrum(self, source_id: int,
                     release: Optional[str] = None) -> Optional[CalibratedSpectrum]:
        """`release` pins the lookup to files of that Gaia release: pass it
        whenever the source_id came from another library file, because ids
        are not guaranteed to mean the same star across releases."""
        sid = int(source_id)
        for conn in self._conns_for(release):
            try:
                cur = conn.cursor()
                cur.execute(
                    "SELECT flux_compressed, flux_error_compressed "
                    "FROM spectra WHERE source_id=?", (sid,))
                row = cur.fetchone()
                if row is not None:
                    return CalibratedSpectrum(
                        source_id=sid,
                        wavelengths=WL_GRID.copy(),
                        flux=_decompress(row[0]),
                        flux_error=_decompress(row[1]) if row[1] else None,
                    )
            except Exception:
                continue
        return None

    def get_source_info(self, source_id: int,
                        release: Optional[str] = None) -> Optional[Dict]:
        sid = int(source_id)
        for conn in self._conns_for(release):
            try:
                cur = conn.cursor()
                cur.execute(
                    "SELECT ra, dec, phot_g_mean_mag FROM sources WHERE source_id=?",
                    (sid,))
                row = cur.fetchone()
                if row:
                    return {"ra": row[0], "dec": row[1], "gmag": row[2]}
            except Exception:
                continue
        return None

    def has_spectrum(self, source_id: int,
                     release: Optional[str] = None) -> bool:
        sid = int(source_id)
        for conn in self._conns_for(release):
            try:
                cur = conn.cursor()
                cur.execute("SELECT 1 FROM spectra WHERE source_id=? LIMIT 1", (sid,))
                if cur.fetchone():
                    return True
            except Exception:
                continue
        return False

    def find_nearest_batch(
        self,
        coords: list[tuple[float, float]],
        radius_arcsec: float = 10.0,
    ) -> dict[int, tuple[int, float]]:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        if not coords or not self._connections:
            return {}

        radius_deg = radius_arcsec / 3600.0
        ras  = [c[0] for c in coords]
        decs = [c[1] for c in coords]
        dec_min = min(decs) - radius_deg
        dec_max = max(decs) + radius_deg
        mid_dec = (min(decs) + max(decs)) / 2.0
        cosd = max(1e-6, abs(math.cos(math.radians(mid_dec))))
        ra_min  = min(ras) - radius_deg / cosd
        ra_max  = max(ras) + radius_deg / cosd

        def _query_file(conn):
            try:
                cur = conn.cursor()
                cur.execute("""
                    SELECT source_id, ra, dec FROM sources
                    WHERE dec BETWEEN ? AND ?
                      AND ra  BETWEEN ? AND ?
                """, (dec_min, dec_max, ra_min, ra_max))
                return cur.fetchall()
            except Exception:
                return []

        all_sources: list[tuple[int, float, float]] = []
        conns = list(self._connections.values())
        with ThreadPoolExecutor(max_workers=min(8, len(conns))) as ex:
            futures = [ex.submit(_query_file, conn) for conn in conns]
            for fut in as_completed(futures):
                try:
                    all_sources.extend(fut.result())
                except Exception:
                    pass

        if not all_sources:
            return {}

        src_ids  = np.array([s[0] for s in all_sources], dtype=np.int64)
        src_ras  = np.array([s[1] for s in all_sources], dtype=np.float64)
        src_decs = np.array([s[2] for s in all_sources], dtype=np.float64)

        # Each star keeps its own metric -- RA scaled by cos(its dec) -- and the
        # nearest source in it within the radius, lowest index on a tie: the
        # rule a full scan per star applied. A k-d tree only narrows the
        # candidates. It measures RA with one cos(dec) for the field, so each
        # ball is widened by that metric's worst ratio to the star's and holds
        # every source the scan could accept; the exact formula then runs on
        # those alone. Same matches and separations, bit for bit, without
        # (stars x sources) work: 13.5 s -> 0.4 s for 30k stars against 40k
        # sources (a synthetic field at IC 1805's density, 2026-11-29).
        from scipy.spatial import cKDTree
        c = np.asarray(coords, dtype=np.float64).reshape(-1, 2)
        c0 = max(1e-6, abs(math.cos(math.radians(float(np.median(c[:, 1]))))))
        tree = cKDTree(np.column_stack([src_ras * c0, src_decs]))
        cos_i = np.maximum(1e-6, np.abs(np.cos(np.radians(c[:, 1]))))
        ball = radius_deg * np.maximum(1.0, c0 / cos_i) * (1.0 + 1e-9) + 1e-12
        cands = tree.query_ball_point(np.column_stack([c[:, 0] * c0, c[:, 1]]), ball)

        results: dict[int, tuple[int, float]] = {}
        for i, (ra, dec) in enumerate(coords):
            idx = cands[i]
            if not idx:
                continue
            idx = np.sort(np.asarray(idx, dtype=np.intp))
            cosd_i = max(1e-6, abs(math.cos(math.radians(dec))))
            dra    = (src_ras[idx]  - ra)  * cosd_i
            ddec   = (src_decs[idx] - dec)
            seps   = np.hypot(dra, ddec) * 3600.0
            j = int(np.argmin(seps))
            if seps[j] <= radius_arcsec:
                results[i] = (int(src_ids[idx[j]]), float(seps[j]))

        return results

    def get_gmags(self, source_ids) -> Dict[int, Optional[float]]:
        """{source_id: phot_g_mean_mag} for many sources: what get_source_info
        gives one id at a time, in a few queries. Files are searched in the
        same order and the first one holding an id wins, as there. Ids no file
        has are left out. 9,431 single lookups took 3.6 s on IC 1805."""
        want = sorted({int(s) for s in source_ids if s is not None})
        out: Dict[int, Optional[float]] = {}
        CHUNK = 900                    # under SQLite's bound-variable limit
        for conn in self._connections.values():
            missing = [s for s in want if s not in out]
            if not missing:
                break
            try:
                cur = conn.cursor()
                for k in range(0, len(missing), CHUNK):
                    part = missing[k:k + CHUNK]
                    cur.execute(
                        "SELECT source_id, phot_g_mean_mag FROM sources "
                        f"WHERE source_id IN ({','.join('?' * len(part))})", part)
                    for sid, gmag in cur.fetchall():
                        out.setdefault(int(sid), gmag)
            except Exception:
                continue
        return out

    def find_nearest(self, ra: float, dec: float,
                     radius_arcsec: float = 3.0) -> Optional[Tuple[int, float]]:
        radius_deg = radius_arcsec / 3600.0
        cosd = max(1e-6, abs(math.cos(math.radians(dec))))
        best_sid, best_sep = None, 1e9

        for conn in self._connections.values():
            try:
                cur = conn.cursor()
                cur.execute("""
                    SELECT source_id, ra, dec FROM sources
                    WHERE dec BETWEEN ? AND ?
                      AND ra  BETWEEN ? AND ?
                """, (
                    dec - radius_deg, dec + radius_deg,
                    ra  - radius_deg / cosd, ra + radius_deg / cosd,
                ))
                for sid, sra, sdec in cur.fetchall():
                    dra  = (sra - ra) * cosd
                    ddec = sdec - dec
                    sep  = math.hypot(dra, ddec) * 3600.0
                    if sep < best_sep:
                        best_sep, best_sid = sep, sid
            except Exception:
                continue

        if best_sid is not None and best_sep <= radius_arcsec:
            return (int(best_sid), float(best_sep))
        return None

    def positions_in_box(self, ra_min: float, ra_max: float,
                         dec_min: float, dec_max: float) -> Tuple[np.ndarray, np.ndarray]:
        """RA and Dec (degrees) of every library star in a box, as two float64
        arrays: the region read find_nearest_batch makes, for callers that need
        the catalog itself (plate_solution_check counts chance matches)."""
        from concurrent.futures import ThreadPoolExecutor

        conns = list(self._connections.values())
        if not conns:
            return np.zeros(0), np.zeros(0)

        def _query_file(conn):
            try:
                cur = conn.cursor()
                cur.execute("""
                    SELECT ra, dec FROM sources
                    WHERE dec BETWEEN ? AND ?
                      AND ra  BETWEEN ? AND ?
                """, (dec_min, dec_max, ra_min, ra_max))
                return cur.fetchall()
            except Exception:
                return []

        rows: list = []
        with ThreadPoolExecutor(max_workers=min(8, len(conns))) as ex:
            for part in ex.map(_query_file, conns):
                rows.extend(part)
        if not rows:
            return np.zeros(0), np.zeros(0)
        arr = np.asarray(rows, dtype=np.float64)
        return arr[:, 0], arr[:, 1]

    def sources_in_box(self, ra_min: float, ra_max: float,
                       dec_min: float, dec_max: float) -> List[Tuple[int, float, float, Optional[float]]]:
        """(source_id, ra, dec, phot_g_mean_mag) of every library star in a box:
        positions_in_box with the ids, for callers that want the whole field
        rather than the nearest star to given points."""
        from concurrent.futures import ThreadPoolExecutor

        conns = list(self._connections.values())
        if not conns:
            return []

        def _query_file(conn):
            try:
                cur = conn.cursor()
                cur.execute("""
                    SELECT source_id, ra, dec, phot_g_mean_mag FROM sources
                    WHERE dec BETWEEN ? AND ?
                      AND ra  BETWEEN ? AND ?
                """, (dec_min, dec_max, ra_min, ra_max))
                return cur.fetchall()
            except Exception:
                return []

        out: Dict[int, Tuple[int, float, float, Optional[float]]] = {}
        with ThreadPoolExecutor(max_workers=min(8, len(conns))) as ex:
            for part in ex.map(_query_file, conns):      # file order: first file wins
                for sid, ra, dec, g in part:
                    out.setdefault(int(sid), (int(sid), float(ra), float(dec), g))
        return list(out.values())

    def get_spectra(self, source_ids,
                    release: Optional[str] = None) -> Dict[int, np.ndarray]:
        """{source_id: flux on WL_GRID} for many sources: what get_spectrum gives
        one id at a time, in a few queries per file. Files are searched in the
        same order and the first one holding an id wins, as there; `release`
        limits the search to that release's files, as there."""
        want = sorted({int(s) for s in source_ids if s is not None})
        out: Dict[int, np.ndarray] = {}
        CHUNK = 900                    # under SQLite's bound-variable limit
        for conn in self._conns_for(release):
            missing = [s for s in want if s not in out]
            if not missing:
                break
            try:
                cur = conn.cursor()
                for k in range(0, len(missing), CHUNK):
                    part = missing[k:k + CHUNK]
                    cur.execute(
                        "SELECT source_id, flux_compressed FROM spectra "
                        f"WHERE source_id IN ({','.join('?' * len(part))})", part)
                    for sid, blob in cur.fetchall():
                        if blob is not None and int(sid) not in out:
                            out[int(sid)] = _decompress(blob)
            except Exception:
                continue
        return out

    def get_group_status(self) -> List[GroupStatus]:
        """
        WARNING: runs COUNT(*) on every installed file. The UI no longer calls
        this — GroupDef.n_items carries exact build-time counts. Kept only for
        external callers; expect it to be slow on the large tiers.
        """
        statuses = []
        for g in GROUP_DEFS:
            installed, missing = [], []
            total_mb = 0.0
            total_spectra = 0
            for fname in g.filenames:
                path = self._dir / fname
                if path.exists():
                    installed.append(fname)
                    total_mb += path.stat().st_size / (1024 * 1024)
                    if fname in self._connections:
                        try:
                            n = self._connections[fname].execute(
                                "SELECT COUNT(*) FROM spectra").fetchone()[0]
                            total_spectra += n
                        except Exception:
                            pass
                else:
                    missing.append(fname)
            statuses.append(GroupStatus(
                group=g,
                installed=installed,
                missing=missing,
                total_mb=total_mb,
                total_spectra=total_spectra,
            ))
        return statuses

    def total_spectra(self) -> int:
        total = 0
        for conn in self._connections.values():
            try:
                total += conn.execute("SELECT COUNT(*) FROM spectra").fetchone()[0]
            except Exception:
                pass
        return total

    def installed_bands(self) -> List[str]:
        return list(self._connections.keys())

    def close_file(self, filename: str):
        conn = self._connections.pop(filename, None)
        self._releases.pop(filename, None)
        if conn:
            try:
                conn.close()
            except Exception:
                pass


# ── Spectral singleton ─────────────────────────────────────────────────────────

_library_instance: Optional[GaiaBulkLibrary] = None


def get_library() -> GaiaBulkLibrary:
    global _library_instance
    if _library_instance is None:
        _library_instance = GaiaBulkLibrary()
    return _library_instance


def refresh_library():
    global _library_instance
    if _library_instance is not None:
        _library_instance.close()
    _library_instance = GaiaBulkLibrary()


# ── Bright stars bundled with SASpro (display only) ────────────────────────────
# The DR4 XP library starts at G 4. Gaia saturates on brighter stars and their
# XP colours run 0.05-0.74 mag too blue in B-V against Hipparcos, so the
# photometry tools (SFCC, SSSC, Magnitude tool, AAVSO export, Continuum
# Subtraction, the WIMI H-R diagram) must not read them. Their spectra still
# show each star's shape, so the 632 DR4 stars with G < 4 ship inside SASpro
# (data/gaia/gaia_xp_bright.sqlite, 0.6 MB, the schema of a library file) for
# the tools that only display spectra and colours: the Stellar Neighborhood
# explorer and WIMI, through get_display_library() and get_spectrum_any().

BRIGHT_XP_FILE = "data/gaia/gaia_xp_bright.sqlite"


class BundledBrightXP(GaiaBulkLibrary):
    """The bundled G < 4 spectra as a one-file GaiaBulkLibrary. Opened
    immutable: it can sit in a read-only install and nothing writes to it."""

    def __init__(self, path: Optional[Path] = None):
        if path is None:
            from setiastro.saspro.resources import _resource_path
            path = Path(_resource_path(BRIGHT_XP_FILE))
        path = Path(path).resolve()
        self._dir = path.parent
        self._connections: Dict[str, sqlite3.Connection] = {}
        self._releases: Dict[str, str] = {}
        if not path.is_file():
            print(f"[BundledBrightXP] {path} is missing; stars brighter than G 4 "
                  "have no XP spectrum")
            return
        try:
            conn = sqlite3.connect(sqlite_uri(path, "mode=ro&immutable=1"),
                                   uri=True, check_same_thread=False)
            self._connections[path.name] = conn
            self._note_release(path.name, conn)
        except Exception as e:
            print(f"[BundledBrightXP] Could not open {path}: {e}")

    def refresh(self):
        pass

    def source_ids(self) -> List[int]:
        out: List[int] = []
        for conn in self._connections.values():
            try:
                out += [int(r[0]) for r in conn.execute("SELECT source_id FROM spectra")]
            except Exception:
                pass
        return out


_bright_instance: Optional[BundledBrightXP] = None


def get_bright_xp() -> BundledBrightXP:
    global _bright_instance
    if _bright_instance is None:
        _bright_instance = BundledBrightXP()
    return _bright_instance


class DisplayXPLibrary:
    """
    The installed XP library plus the bundled bright stars, for tools that only
    show spectra and colours. The installed library answers first; the bundled
    file fills in the stars it lacks (G < 4 under DR4). A DR3 library already
    holds most of them from G 2.2 (357 of the 632 under the same source_id, the
    same star), so whole-field reads leave out a bundled star that a library
    star within 3.5" and 1 mag already covers.
    """

    _DUP_ARCSEC = 3.5
    _DUP_DMAG = 1.0

    def __init__(self, library: Optional[GaiaBulkLibrary] = None,
                 bright: Optional[BundledBrightXP] = None):
        self._lib = library if library is not None else get_library()
        self._bright = bright if bright is not None else get_bright_xp()

    def _parts(self):
        return [p for p in (self._lib, self._bright) if p is not None]

    def has_installed_library(self) -> bool:
        """True when the user has installed XP tiers, not just the bundled stars."""
        return bool(self._lib.installed_bands())

    def installed_bands(self) -> List[str]:
        out: List[str] = []
        for p in self._parts():
            out += p.installed_bands()
        return out

    def release_counts(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for p in self._parts():
            for rel, n in p.release_counts().items():
                out[rel] = out.get(rel, 0) + n
        return out

    def release(self) -> Optional[str]:
        """The installed library's release (its labels and colour terms), or
        the bundled file's when no library is installed."""
        if self.has_installed_library():
            return self._lib.release()
        return self._bright.release()

    def find_nearest(self, ra: float, dec: float,
                     radius_arcsec: float = 3.0) -> Optional[Tuple[int, float]]:
        best = None
        for p in self._parts():
            hit = p.find_nearest(ra, dec, radius_arcsec=radius_arcsec)
            if hit is not None and (best is None or hit[1] < best[1]):
                best = hit
        return best

    def get_spectrum(self, source_id: int,
                     release: Optional[str] = None) -> Optional[CalibratedSpectrum]:
        for p in self._parts():
            spec = p.get_spectrum(source_id, release=release)
            if spec is not None:
                return spec
        return None

    def get_source_info(self, source_id: int,
                        release: Optional[str] = None) -> Optional[Dict]:
        for p in self._parts():
            info = p.get_source_info(source_id, release=release)
            if info:
                return info
        return None

    def has_spectrum(self, source_id: int, release: Optional[str] = None) -> bool:
        return any(p.has_spectrum(source_id, release=release) for p in self._parts())

    def get_spectra(self, source_ids,
                    release: Optional[str] = None) -> Dict[int, np.ndarray]:
        want = {int(s) for s in source_ids if s is not None}
        out: Dict[int, np.ndarray] = {}
        for p in self._parts():
            missing = [s for s in want if s not in out]
            if not missing:
                break
            for sid, flux in p.get_spectra(missing, release=release).items():
                out.setdefault(int(sid), flux)
        return out

    def sources_in_box(self, ra_min: float, ra_max: float,
                       dec_min: float, dec_max: float) -> List[Tuple[int, float, float, Optional[float]]]:
        rows = list(self._lib.sources_in_box(ra_min, ra_max, dec_min, dec_max))
        extra = self._bright.sources_in_box(ra_min, ra_max, dec_min, dec_max)
        have = {int(r[0]) for r in rows}
        extra = [r for r in extra if int(r[0]) not in have]
        if not extra or not rows:
            return rows + extra
        ra = np.array([r[1] for r in rows], dtype=np.float64)
        dec = np.array([r[2] for r in rows], dtype=np.float64)
        g = np.array([np.nan if r[3] is None else r[3] for r in rows], dtype=np.float64)
        for sid, bra, bdec, bg in extra:
            cosd = max(1e-6, abs(math.cos(math.radians(bdec))))
            dra = ((ra - bra + 180.0) % 360.0 - 180.0) * cosd
            near = np.hypot(dra, dec - bdec) * 3600.0 <= self._DUP_ARCSEC
            if bg is not None and np.any(np.abs(g[near] - bg) <= self._DUP_DMAG):
                continue                      # the library already has this star
            rows.append((sid, bra, bdec, bg))
        return rows


def get_display_library() -> DisplayXPLibrary:
    """get_library() with the bundled G < 4 stars added: for display only,
    never for photometry (see BRIGHT_XP_FILE)."""
    return DisplayXPLibrary(get_library(), get_bright_xp())


# ══════════════════════════════════════════════════════════════════════════════
#  Astrometric data layer  (new)
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class StarRecord:
    source_id: int
    ra: float
    dec: float
    pmra: Optional[float]
    pmdec: Optional[float]
    parallax: Optional[float]
    ref_epoch: float
    gmag: Optional[float]
    ruwe: Optional[float]
    astrometric_params_solved: Optional[int]
    # DR4 tiers carry these; DR3 tiers have no such columns and leave them None
    bp_rp: Optional[float] = None
    parallax_error: Optional[float] = None


class GaiaAstrometricLibrary(_ReleaseTracking):
    """
    Unified lookup layer over the installed Gaia astrometric SQLite bands
    (built by gaia_astrometric_builder.py; DR3 or DR4, see gaia_release.py).
    Uses the same dec_zone + ra composite-index "zone file" technique the
    builder documents, so bounding-box/radius queries stay fast without needing
    SQLite's R-Tree extension (which isn't guaranteed to be compiled into every
    platform's SQLite under a frozen build).

    Each StarRecord carries its own row's ref_epoch, so a library holding DR3
    (J2016.0) and DR4 (J2017.5) tiers stays correct for anyone who propagates.
    DR4 tiers store ref_epoch NULL on rows at the release epoch (the tier's
    metadata `ref_epoch` holds it); the query fills it back in per file.
    """

    def __init__(self, library_dir: Optional[Path] = None):
        self._dir = library_dir or get_astro_library_dir()
        self._connections: Dict[str, sqlite3.Connection] = {}
        self._releases: Dict[str, str] = {}
        self._epochs: Dict[str, float] = {}      # fallback for a NULL ref_epoch
        self._colour_cols: Dict[str, str] = {}   # per file: "bp_rp, parallax_error" or NULLs
        self._zone_height_deg = 1.0
        self._open_installed()

    def _open_installed(self):
        # The distributed tier files are named gaia_astro_lt15.sqlite,
        # gaia_astro_150_160.sqlite, ... gaia_astro_gt213.sqlite. (The
        # gaia_astro_dec_*.sqlite files are the *build-time* declination bands,
        # never shipped.) Exclude the neighborhood extract, which has its own
        # schema and its own library class.
        _apply_pending_updates(self._dir, "gaia_astro_*.sqlite")
        for path in sorted(self._dir.glob("gaia_astro_*.sqlite")):
            fname = path.name
            if fname == NEIGHBORHOOD_FILENAME:
                continue
            if fname not in self._connections:
                try:
                    conn = sqlite3.connect(str(path), check_same_thread=False)
                    conn.execute("PRAGMA query_only = ON;")
                    self._connections[fname] = conn
                    self._note_release(fname, conn)
                    self._epochs[fname] = fallback_epoch_of_connection(conn)
                    try:
                        cols = {r[1] for r in conn.execute("PRAGMA table_info(stars)")}
                    except Exception:
                        cols = set()
                    self._colour_cols[fname] = ", ".join(
                        c if c in cols else "NULL" for c in ("bp_rp", "parallax_error"))
                    try:
                        row = conn.execute(
                            "SELECT value FROM metadata WHERE key='zone_height_deg'"
                        ).fetchone()
                        if row:
                            self._zone_height_deg = float(row[0])
                    except Exception:
                        pass
                except Exception as e:
                    print(f"[GaiaAstrometricLibrary] Could not open {fname}: {e}")
        self._report_mix("GaiaAstrometricLibrary")

    def refresh(self):
        self._dir = get_astro_library_dir()
        self._open_installed()

    def close(self):
        for conn in self._connections.values():
            try:
                conn.close()
            except Exception:
                pass
        self._connections.clear()
        self._releases.clear()
        self._epochs.clear()
        self._colour_cols.clear()

    def close_file(self, filename: str):
        conn = self._connections.pop(filename, None)
        self._releases.pop(filename, None)
        self._epochs.pop(filename, None)
        self._colour_cols.pop(filename, None)
        if conn:
            try:
                conn.close()
            except Exception:
                pass

    def installed_bands(self) -> List[str]:
        return list(self._connections.keys())

    def _dec_zone_of(self, dec: float) -> int:
        return int(math.floor((dec + 90.0) / self._zone_height_deg))

    def find_stars_in_box(
        self,
        ra_lo: float, ra_hi: float,
        dec_lo: float, dec_hi: float,
        max_mag: Optional[float] = None,
    ) -> List[StarRecord]:
        """
        Bounding-box query using the dec_zone + ra composite index.
        Handles RA wraparound at 0/360 by splitting into two ranges
        when ra_lo > ra_hi (i.e. the box crosses the meridian).
        """
        if not self._connections:
            return []

        zone_lo = self._dec_zone_of(dec_lo)
        zone_hi = self._dec_zone_of(dec_hi)

        ra_ranges = ([(ra_lo, 360.0), (0.0, ra_hi)] if ra_lo > ra_hi
                    else [(ra_lo, ra_hi)])

        mag_clause = " AND phot_g_mean_mag < ?" if max_mag is not None else ""
        results: List[StarRecord] = []

        # One query PER ZONE, with dec_zone fixed by equality.
        #
        # ix_zone is (dec_zone, ra), and an index can only use a column as a
        # bound while every column to its left is pinned to a single value.
        # "dec_zone BETWEEN ? AND ?" is a range on the LEADING column, so ra
        # stops being a bound and becomes a filter: SQLite walks every row in
        # the zone span and throws most of them away.
        #
        #   dec_zone BETWEEN  ->  SEARCH stars USING INDEX ix_zone (dec_zone>? AND dec_zone<?)
        #   dec_zone =        ->  SEARCH stars USING INDEX ix_zone (dec_zone=? AND ra>? AND ra<?)
        #
        # Measured on a 1.55 deg field: 31 stars returned, 5,316 rows walked
        # to find them. A narrow field was 527x. The waste scales with the
        # table, so on the Bright tier it is millions of rows decoded per box
        # -- which is why this is slow while the CPU sits idle. Each zone is
        # one extra round trip, and even an all-sky dec span is only 180 of
        # them, so the loop costs nothing next to what it saves.
        for fname, conn in self._connections.items():
            epoch = self._epochs.get(fname, 2016.0)
            extra = self._colour_cols.get(fname, "NULL, NULL")
            for r_lo, r_hi in ra_ranges:
                for zone in range(zone_lo, zone_hi + 1):
                    try:
                        sql = (
                            "SELECT source_id, ra, dec, pmra, pmdec, parallax, "
                            "COALESCE(ref_epoch, ?), phot_g_mean_mag, ruwe, "
                            "astrometric_params_solved, " + extra + " "
                            "FROM stars WHERE dec_zone = ? "
                            "AND ra BETWEEN ? AND ?" + mag_clause
                        )
                        params = [epoch, zone, r_lo, r_hi]
                        if max_mag is not None:
                            params.append(max_mag)
                        # Iterate the cursor rather than fetchall(): the rows
                        # become StarRecords one at a time instead of
                        # materialising the whole tuple list first.
                        for row in conn.execute(sql, params):
                            results.append(StarRecord(
                                source_id=row[0], ra=row[1], dec=row[2],
                                pmra=row[3], pmdec=row[4], parallax=row[5],
                                ref_epoch=row[6], gmag=row[7], ruwe=row[8],
                                astrometric_params_solved=row[9],
                                bp_rp=row[10], parallax_error=row[11],
                            ))
                    except Exception:
                        continue

        # Zone bounds are coarser than the exact box — final precise dec filter.
        return [s for s in results if dec_lo <= s.dec <= dec_hi]

    def find_stars_near(
        self, ra: float, dec: float,
        radius_arcsec: float = 60.0,
        max_mag: Optional[float] = None,
    ) -> List[Tuple[StarRecord, float]]:
        """Returns (StarRecord, separation_arcsec) pairs within radius, nearest first."""
        radius_deg = radius_arcsec / 3600.0
        cosd = max(1e-6, abs(math.cos(math.radians(dec))))
        box = self.find_stars_in_box(
            ra - radius_deg / cosd, ra + radius_deg / cosd,
            dec - radius_deg, dec + radius_deg,
            max_mag=max_mag,
        )
        out = []
        for s in box:
            dra  = (s.ra - ra) * cosd
            ddec = s.dec - dec
            sep  = math.hypot(dra, ddec) * 3600.0
            if sep <= radius_arcsec:
                out.append((s, sep))
        out.sort(key=lambda t: t[1])
        return out

    def get_group_status(self) -> List[GroupStatus]:
        """
        WARNING: runs COUNT(*) on every installed file — on the deep tiers that
        is a full scan of a multi-GB WITHOUT ROWID table. The UI uses
        GroupDef.n_items instead. Kept only for external callers.
        """
        statuses = []
        for g in ASTRO_GROUP_DEFS:
            installed, missing = [], []
            total_mb = 0.0
            total_stars = 0
            for fname in g.filenames:
                path = self._dir / fname
                if path.exists():
                    installed.append(fname)
                    total_mb += path.stat().st_size / (1024 * 1024)
                    if fname in self._connections:
                        try:
                            n = self._connections[fname].execute(
                                "SELECT COUNT(*) FROM stars").fetchone()[0]
                            total_stars += n
                        except Exception:
                            pass
                else:
                    missing.append(fname)
            statuses.append(GroupStatus(
                group=g, installed=installed, missing=missing,
                total_mb=total_mb, total_spectra=total_stars,
            ))
        return statuses

    def total_stars(self) -> int:
        total = 0
        for conn in self._connections.values():
            try:
                total += conn.execute("SELECT COUNT(*) FROM stars").fetchone()[0]
            except Exception:
                pass
        return total


# ── Astrometric singleton ──────────────────────────────────────────────────────

_astro_library_instance: Optional[GaiaAstrometricLibrary] = None


def get_astro_library() -> GaiaAstrometricLibrary:
    global _astro_library_instance
    if _astro_library_instance is None:
        _astro_library_instance = GaiaAstrometricLibrary()
    return _astro_library_instance


def refresh_astro_library():
    global _astro_library_instance
    if _astro_library_instance is not None:
        _astro_library_instance.close()
    _astro_library_instance = GaiaAstrometricLibrary()


# ══════════════════════════════════════════════════════════════════════════════
#  Neighborhood data layer  (3D explorer)
# ══════════════════════════════════════════════════════════════════════════════

# ICRS -> galactic rotation (Hipparcos A_G'), v_gal = _ICRS_TO_GAL @ v_icrs.
# The same matrix gaia_neighborhood_builder.py baked into the DR3 extract, so
# both sources place a star identically. +X to the galactic centre, +Z to the
# north galactic pole.
_ICRS_TO_GAL = np.array([
    [-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],
    [ 0.4941094278755837, -0.4448296299600112,  0.7469822444972189],
    [-0.8676661490190047, -0.1980763734312015,  0.4559837761750669],
])


@dataclass
class _NearTier:
    """A DR4 tier file carrying the explorer's partial index."""
    fname:  str
    conn:   sqlite3.Connection
    where:  str              # metadata near_index_where, repeated verbatim
    max_pc: Optional[float]
    rows:   int
    mag_lo: float = -math.inf   # the tier's G range [mag_lo, mag_hi)
    mag_hi: float = math.inf


class GaiaNeighborhoodLibrary:
    """
    The Stellar Neighborhood Explorer's stars, from one of two sources.

    DR4 tier files (preferred). gaia_astro_split_tiers.py gives every tier a
    covering partial index, idx_stars_near, on its reliable-parallax stars
    (parallax > 5 * parallax_error, unreliable_astrometry = 0, within
    near_index_max_pc). Its WHERE text is in the tier's metadata
    (`near_index_where`) and every query repeats it verbatim: that is what
    lets SQLite use the index. Galactic XYZ is computed in numpy at load.
    Completeness follows the installed depth: a library to G 18 shows the
    neighborhood to G 18 (wishlist #13; there is no separate extract in DR4).

    gaia_astro_lt15.sqlite also carries near_faint: the same stars with
    G >= 17 within 300 pc, copied from the fainter tiers (Frank, 2026-12-04),
    so the Bright group alone shows the neighborhood complete to 300 pc. A
    near_faint star is used only while the tier holding its G is not
    installed; once it is, that tier serves it, so nothing appears twice.

    gaia_neighborhood.sqlite (DR3), used when no installed tier carries the
    index, and also mid-upgrade while lt15 is not yet DR4 (DR4 tiers without
    near_faint are complete only in their own G range): the precomputed
    extract of every DR3 source with a usable parallax
    inside 300 pc, XYZ baked in. DR3 has no parallax_error, so reliability
    there rests on parallax > 0, a RUWE cut at query time, and the
    conservative 300 pc radius.
    """

    def __init__(self, library_dir: Optional[Path] = None):
        self._dir = library_dir or get_astro_library_dir()
        self._conn: Optional[sqlite3.Connection] = None
        self._release: Optional[str] = None
        self._tiers: List[_NearTier] = []
        self._supp: Optional[sqlite3.Connection] = None   # lt15, for near_faint
        self._supp_used: Optional[int] = None             # cached count
        self._open()

    def _path(self) -> Path:
        return self._dir / NEIGHBORHOOD_FILENAME

    def _open(self):
        self._open_tiers()
        p = self._path()
        if self._tiers and self._supp is None and p.exists():
            # A DR3 -> DR4 upgrade under way: until the Bright group's lt15,
            # which carries the faint nearby stars, is DR4, the DR3 extract is
            # the more complete source. (A Faint-only DR4 set reaches 1 kpc
            # but holds G 17-18 only.)
            self.close()
        if self._tiers:
            return
        if not p.exists():
            return
        try:
            self._conn = sqlite3.connect(str(p), check_same_thread=False)
            self._conn.execute("PRAGMA query_only = ON;")
            self._release = release_of_connection(self._conn)
        except Exception as e:
            print(f"[GaiaNeighborhoodLibrary] Could not open {p.name}: {e}")
            self._conn = None
            self._release = None

    def _open_tiers(self):
        """Every installed tier whose metadata names an explorer index."""
        # quiet: the astrometric library may hold the old files; it reports.
        _apply_pending_updates(self._dir, "gaia_astro_*.sqlite", quiet=True)
        releases: Dict[str, int] = {}
        for p in sorted(self._dir.glob("gaia_astro_*.sqlite")):
            if p.name == NEIGHBORHOOD_FILENAME:
                continue
            conn = None
            try:
                conn = sqlite3.connect(str(p), check_same_thread=False)
                conn.execute("PRAGMA query_only = ON;")
                meta = dict(conn.execute(
                    "SELECT key, value FROM metadata WHERE key IN "
                    "('near_index_where', 'near_index_max_pc', 'near_index_rows', "
                    "'mag_lo', 'mag_hi', 'near_faint_rows')"
                ).fetchall())
            except Exception:
                meta = {}
            where = meta.get("near_index_where")
            if not where:
                if conn is not None:
                    conn.close()
                continue

            def _num(key, default):
                try:
                    v = float(meta.get(key) or "nan")
                except ValueError:
                    v = float("nan")
                return v if math.isfinite(v) else default

            max_pc = _num("near_index_max_pc", None)
            self._tiers.append(_NearTier(
                fname=p.name, conn=conn, where=where, max_pc=max_pc,
                rows=int(meta.get("near_index_rows") or 0),
                mag_lo=_num("mag_lo", -math.inf), mag_hi=_num("mag_hi", math.inf)))
            if meta.get("near_faint_rows"):
                self._supp = conn
            rel = release_of_connection(conn)
            releases[rel] = releases.get(rel, 0) + 1
        if releases:
            self._release = max(releases, key=releases.get)

    def release(self) -> Optional[str]:
        """Gaia release of the stars served ('DR3', 'DR4'); None if not
        installed. Their source_ids belong to this release: look them up in
        other library files only with that release pinned."""
        return self._release

    def uses_tiers(self) -> bool:
        """True when the stars come from DR4 tier files, not the DR3 extract."""
        return bool(self._tiers)

    def refresh(self):
        self.close()
        self._dir = get_astro_library_dir()
        self._open()

    def close(self):
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None
        for t in self._tiers:
            try:
                t.conn.close()
            except Exception:
                pass
        self._tiers = []
        self._supp = None                  # one of the tiers' connections
        self._supp_used = None
        self._release = None

    def is_installed(self) -> bool:
        return bool(self._tiers) or self._conn is not None

    def max_pc(self) -> float:
        """Farthest distance served: the tiers' index radius, or the radius
        the DR3 extract was built with."""
        if self._tiers:
            radii = [t.max_pc for t in self._tiers if t.max_pc]
            return min(radii) if radii else NEIGHBORHOOD_MAX_PC
        if self._conn is None:
            return NEIGHBORHOOD_MAX_PC
        try:
            row = self._conn.execute(
                "SELECT value FROM metadata WHERE key='max_pc'").fetchone()
            return float(row[0]) if row else NEIGHBORHOOD_MAX_PC
        except Exception:
            return NEIGHBORHOOD_MAX_PC

    def _supp_sql(self) -> Tuple[str, list]:
        """SQL keeping the near_faint rows whose own tier is not installed:
        NOT over the installed tiers' merged G ranges."""
        ranges: List[List[float]] = []
        for lo, hi in sorted((t.mag_lo, t.mag_hi) for t in self._tiers):
            if ranges and lo <= ranges[-1][1]:
                ranges[-1][1] = max(ranges[-1][1], hi)
            else:
                ranges.append([lo, hi])
        terms, params = [], []
        for lo, hi in ranges:
            parts = []
            if math.isfinite(lo):
                parts.append("phot_g_mean_mag >= ?")
                params.append(lo)
            if math.isfinite(hi):
                parts.append("phot_g_mean_mag < ?")
                params.append(hi)
            terms.append("(" + (" AND ".join(parts) or "1") + ")")
        return (f" AND NOT ({' OR '.join(terms)})" if terms else ""), params

    def total_stars(self) -> int:
        if self._tiers:
            n = sum(t.rows for t in self._tiers)
            if self._supp is not None:
                if self._supp_used is None:
                    sql, params = self._supp_sql()
                    try:
                        self._supp_used = int(self._supp.execute(
                            f"SELECT count(*) FROM near_faint WHERE 1{sql}",
                            params).fetchone()[0])
                    except Exception:
                        self._supp_used = 0
                n += self._supp_used
            return n
        if self._conn is None:
            return 0
        try:
            return self._conn.execute("SELECT COUNT(*) FROM neighborhood").fetchone()[0]
        except Exception:
            return 0

    @staticmethod
    def _gal_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray, dist_pc: np.ndarray) -> np.ndarray:
        """Galactic Cartesian XYZ in pc, Sun at the origin; (N, 3) float64."""
        ra = np.radians(ra_deg)
        dec = np.radians(dec_deg)
        cd = np.cos(dec)
        v = np.stack([cd * np.cos(ra), cd * np.sin(ra), np.sin(dec)], axis=1)
        return (v @ _ICRS_TO_GAL.T) * dist_pc[:, None]

    @staticmethod
    def _wedge_radec_box(wedge) -> Tuple[str, list]:
        """A loose ICRS (ra, dec) box around a galactic wedge, as SQL.

        Only a prefilter -- the exact wedge test still runs on XYZ -- so it may
        be loose but must never cut into the wedge. Its point is that ra and
        dec are in the explorer index, so rows far outside the wedge are
        dropped at C speed instead of becoming Python tuples: a 10-degree wedge
        to 1 kpc otherwise reads every star out to a few hundred pc.

        On the sphere dec and ra have no extrema away from the celestial poles,
        so over a wedge that holds no pole they peak on its boundary, which is
        sampled densely here. Returns ("", []) when a box would not help: no
        longitude limit, a pole inside, or the box near a pole.
        """
        l0, b0, half_l, half_b = (float(v) for v in wedge)
        if half_l >= 90.0:
            return "", []
        b_lo = max(-90.0, b0 - half_b)
        b_hi = min(90.0, b0 + half_b)

        def _inside(l, b):
            dl = (l - l0 + 180.0) % 360.0 - 180.0
            return b_lo <= b <= b_hi and abs(dl) <= half_l

        for z in (1.0, -1.0):                      # celestial poles, galactic l/b
            g = _ICRS_TO_GAL @ np.array([0.0, 0.0, z])
            if _inside(math.degrees(math.atan2(g[1], g[0])) % 360.0,
                       math.degrees(math.asin(max(-1.0, min(1.0, g[2]))))):
                return "", []

        step = 0.1
        ls = np.linspace(l0 - half_l, l0 + half_l, max(3, int(2 * half_l / step) + 1))
        bs = np.linspace(b_lo, b_hi, max(3, int((b_hi - b_lo) / step) + 1))
        L = np.radians(np.concatenate([ls, ls, np.full(bs.size, l0 - half_l),
                                       np.full(bs.size, l0 + half_l)]))
        B = np.radians(np.concatenate([np.full(ls.size, b_lo), np.full(ls.size, b_hi),
                                       bs, bs]))
        v = _ICRS_TO_GAL.T @ np.vstack([np.cos(B) * np.cos(L), np.cos(B) * np.sin(L),
                                        np.sin(B)])
        dec = np.degrees(np.arcsin(np.clip(v[2], -1.0, 1.0)))
        pad = 0.25
        dec_lo, dec_hi = float(dec.min()) - pad, float(dec.max()) + pad
        sql, params = " AND dec BETWEEN ? AND ?", [dec_lo, dec_hi]
        if max(abs(dec_lo), abs(dec_hi)) > 80.0:
            return sql, params                     # ra changes too fast up there
        ra = np.sort(np.degrees(np.arctan2(v[1], v[0])) % 360.0)
        gaps = np.diff(np.concatenate([ra, [ra[0] + 360.0]]))
        k = int(np.argmax(gaps))
        if gaps[k] < 5.0:
            return sql, params                     # wraps the whole sky
        ra_pad = pad / math.cos(math.radians(max(abs(dec_lo), abs(dec_hi))))
        ra_lo = (float(ra[(k + 1) % ra.size]) - ra_pad) % 360.0   # arc starts after the gap
        ra_hi = (float(ra[k]) + ra_pad) % 360.0
        if ra_lo <= ra_hi:
            return sql + " AND ra BETWEEN ? AND ?", params + [ra_lo, ra_hi]
        return sql + " AND (ra >= ? OR ra <= ?)", params + [ra_lo, ra_hi]

    def _load_region_tiers(self, extent_pc, shape, max_ruwe, max_gmag, limit,
                           min_pc, wedge, use_box: bool = True) -> Dict[str, np.ndarray]:
        """load_region over the DR4 tiers' explorer index.

        Every tier is read nearest-first (parallax descending, straight off its
        covering index) and the streams are merged: the tier whose stream has
        reached the shortest distance is read next, so every star nearer than
        that frontier has been seen. Reading stops once `limit` passing stars
        lie inside the frontier, which makes the result exactly the extract's
        ORDER BY dist_pc LIMIT -- without reading each tier to `limit` on its
        own (at 1 kpc that was ~50M rows for a 2M-point view).

        Cube and wedge need XYZ and are tested here; a wedge also gets an ICRS
        box in SQL (_wedge_radec_box). use_box=False exists for testing that
        the box never changes the answer."""
        e = float(extent_pc)
        limit = int(limit)
        reach = e * math.sqrt(3.0) if shape == "cube" else e
        plx_lo = 1000.0 / reach if reach > 0 else 0.0
        plx_hi = 1000.0 / float(min_pc) if (min_pc is not None and min_pc > 0.0) else None
        extra, extra_params = "", []
        if plx_hi is not None:
            extra += " AND parallax <= ?"
            extra_params.append(plx_hi)
        if max_ruwe is not None:
            # NULL ruwe passes, as in the extract: every row here has a
            # parallax, so a NULL is rare and dropping it would be silent.
            extra += " AND (ruwe IS NULL OR ruwe < ?)"
            extra_params.append(float(max_ruwe))
        if max_gmag is not None:
            extra += " AND phot_g_mean_mag IS NOT NULL AND phot_g_mean_mag <= ?"
            extra_params.append(float(max_gmag))
        if wedge is not None:
            l0, b0, half_l, half_b = wedge
            sin_lo = math.sin(math.radians(max(-90.0, b0 - half_b)))
            sin_hi = math.sin(math.radians(min(90.0, b0 + half_b)))
            cl0, sl0 = math.cos(math.radians(l0)), math.sin(math.radians(l0))
            cdl2 = math.cos(math.radians(half_l)) ** 2
            if use_box:
                box_sql, box_params = self._wedge_radec_box(wedge)
                extra += box_sql
                extra_params += box_params

        streams = []
        for t in self._tiers:
            # The index's own WHERE (repeated verbatim so SQLite will use the
            # partial index) carries "parallax >= 1.0" too. Without STAT4 the
            # planner cannot tell which lower bound is tighter and ranged from
            # 1.0: every query walked the tier's whole index, 0.5 s a tier for
            # 4,000 stars. likelihood() marks ours as the selective one.
            sql = ("SELECT source_id, parallax, ra, dec, phot_g_mean_mag, ruwe FROM stars "
                   f"WHERE likelihood(parallax >= ?, 0.001) AND {t.where}{extra} "
                   "ORDER BY parallax DESC")
            try:
                cur = t.conn.execute(sql, [plx_lo] + extra_params)
            except Exception as e2:
                print(f"[GaiaNeighborhoodLibrary] {t.fname}: query failed: {e2}")
                continue
            streams.append({"cur": cur, "front": 0.0, "done": False, "chunk": 20_000,
                            "parts": [], "pass_dist": []})
        if self._supp is not None:
            # lt15's faint nearby stars, keyed on parallax, minus any whose own
            # tier is installed (that tier's stream has them).
            supp_sql, supp_params = self._supp_sql()
            try:
                cur = self._supp.execute(
                    "SELECT source_id, parallax, ra, dec, phot_g_mean_mag, ruwe FROM near_faint "
                    f"WHERE parallax >= ?{extra}{supp_sql} ORDER BY parallax DESC",
                    [plx_lo] + extra_params + supp_params)
                streams.append({"cur": cur, "front": 0.0, "done": False, "chunk": 20_000,
                                "parts": [], "pass_dist": []})
            except Exception as e2:
                print(f"[GaiaNeighborhoodLibrary] near_faint: query failed: {e2}")

        def _read(s):
            rows = s["cur"].fetchmany(s["chunk"])
            s["chunk"] = min(s["chunk"] * 2, 400_000)
            if not rows:
                s["done"] = True
                return
            cols = list(zip(*rows))
            sid = np.array(cols[0], dtype=np.int64)
            plx = np.array(cols[1], dtype=np.float64)
            ra = np.array(cols[2], dtype=np.float64)
            dec = np.array(cols[3], dtype=np.float64)
            gmag = np.array(cols[4], dtype=np.float64)      # None -> nan
            ruwe = np.array(cols[5], dtype=np.float64)
            dist = 1000.0 / plx
            s["front"] = float(dist[-1])
            xyz = self._gal_xyz(ra, dec, dist)
            keep = np.ones(len(rows), dtype=bool)
            if shape == "cube":
                keep &= (np.abs(xyz) <= e).all(axis=1)
            if wedge is not None:
                x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
                keep &= (z >= dist * sin_lo) & (z <= dist * sin_hi)
                if half_l < 90.0:
                    dot = x * cl0 + y * sl0
                    keep &= (dot >= 0) & (dot * dot >= (x * x + y * y) * cdl2)
            if keep.any():
                s["parts"].append((sid[keep], xyz[keep], dist[keep], gmag[keep],
                                   ruwe[keep], ra[keep], dec[keep]))
                s["pass_dist"].append(dist[keep])

        for s in streams:
            _read(s)
        while True:
            live = [s for s in streams if not s["done"]]
            if not live:
                break
            slowest = min(live, key=lambda s: s["front"])
            frontier = slowest["front"]
            # Each stream's passing distances ascend, chunk after chunk.
            known = sum(int(np.searchsorted(d, frontier, side="right"))
                        for s in streams for d in s["pass_dist"])
            if known >= limit:
                break
            _read(slowest)
        for s in streams:
            s["cur"].close()

        parts = [p for s in streams for p in s["parts"]]
        if not parts:
            return {k: np.empty(0, dtype=t) for k, t in (
                ("source_id", np.int64), ("dist_pc", np.float32),
                ("gmag", np.float32), ("ruwe", np.float32),
                ("ra", np.float64), ("dec", np.float64),
            )} | {"xyz": np.empty((0, 3), dtype=np.float32)}
        sid, xyz, dist, gmag, ruwe, ra, dec = (np.concatenate(c) for c in zip(*parts))
        order = np.argsort(dist, kind="stable")[:limit]
        return {"source_id": sid[order], "xyz": xyz[order].astype(np.float32),
                "dist_pc": dist[order].astype(np.float32),
                "gmag": gmag[order].astype(np.float32),
                "ruwe": ruwe[order].astype(np.float32),
                "ra": ra[order], "dec": dec[order]}

    def load_region(
        self,
        extent_pc: float,
        shape: str = "sphere",
        max_ruwe: Optional[float] = 1.4,
        max_gmag: Optional[float] = None,
        limit: int = 2_000_000,
        min_pc: Optional[float] = None,
        wedge: Optional[tuple] = None,     # (l0, b0, half_l, half_b) degrees
    ) -> Optional[Dict[str, np.ndarray]]:
        """
        Fetch every star inside a region, optionally RUWE- and magnitude-cut,
        nearest first. Returns numpy arrays ready for GLScatterPlotItem, or
        None if the library isn't installed.

        shape:
          "sphere" — dist_pc <= extent_pc  (the classic radius query)
          "cube"   — |x|,|y|,|z| <= extent_pc: an axis-aligned box of HALF-side
                     extent_pc centred on the Sun. The box spans ±extent_pc on
                     each axis, exactly matching the drawn grid, so it fills the
                     square's corners a sphere of the same radius leaves empty.

        `limit` is a hard cap so an accidental 300 pc + no-cuts query can't try
        to push ~14M points into a vertex buffer and wedge the UI.
        """
        if self._tiers:
            return self._load_region_tiers(extent_pc, shape, max_ruwe, max_gmag,
                                           limit, min_pc, wedge)
        if self._conn is None:
            return None

        e = float(extent_pc)
        if shape == "cube":
            # A cube of half-side e is contained in the sphere of radius e*sqrt(3),
            # so this dist_pc bound excludes nothing inside the box but lets SQLite
            # prune with the dist_pc index before the per-axis test — an index
            # range scan instead of a full-table scan of ~14M rows.
            where = [
                "dist_pc <= ?",
                "x_pc BETWEEN ? AND ?",
                "y_pc BETWEEN ? AND ?",
                "z_pc BETWEEN ? AND ?",
            ]
            params: list = [e * math.sqrt(3.0), -e, e, -e, e, -e, e]
        else:
            where = ["dist_pc <= ?"]
            params = [e]
        # Inner radius: a floor on dist_pc carves a shell (sphere) or a box with
        # the inner sphere hollowed out (cube). Kept on the dist_pc index.
        if min_pc is not None and min_pc > 0.0:
            where.append("dist_pc >= ?")
            params.append(float(min_pc))
        # Angular wedge: a cone of galactic directions centred on (l0, b0) with
        # half-widths half_l (longitude / along the plane) and half_b (latitude /
        # north–south). Expressed purely on x/y/z so it needs no SQL trig (not
        # guaranteed in a frozen SQLite) and stays on the dist_pc index.
        if wedge is not None:
            l0, b0, half_l, half_b = wedge
            # NS band -> z bounds:  b in [b0±hb]  <=>  z/dist in [sin lo, sin hi].
            b_lo = max(-90.0, b0 - half_b)
            b_hi = min(90.0, b0 + half_b)
            where.append("z_pc >= dist_pc * ?")
            params.append(math.sin(math.radians(b_lo)))
            where.append("z_pc <= dist_pc * ?")
            params.append(math.sin(math.radians(b_hi)))
            # Longitude band (skip at >=90° = no limit). dot = x·cos l0 + y·sin l0
            # = |xy|·cos(Δl); |Δl|<=hl  <=>  dot>=0 and dot² >= (x²+y²)cos²(hl).
            if half_l < 90.0:
                cl0 = math.cos(math.radians(l0))
                sl0 = math.sin(math.radians(l0))
                cdl2 = math.cos(math.radians(half_l)) ** 2
                where.append("(x_pc * ? + y_pc * ?) >= 0")
                params.extend([cl0, sl0])
                where.append("(x_pc * ? + y_pc * ?) * (x_pc * ? + y_pc * ?) "
                             ">= (x_pc * x_pc + y_pc * y_pc) * ?")
                params.extend([cl0, sl0, cl0, sl0, cdl2])
        if max_ruwe is not None:
            # NULL ruwe passes: any row here has a parallax, so it came from a
            # 5- or 6-parameter solution and should carry a RUWE. NULLs are rare
            # and dropping them silently would be a quiet data loss.
            where.append("(ruwe IS NULL OR ruwe < ?)")
            params.append(float(max_ruwe))
        if max_gmag is not None:
            where.append("(phot_g_mean_mag IS NOT NULL AND phot_g_mean_mag <= ?)")
            params.append(float(max_gmag))
        params.append(int(limit))

        sql = (
            "SELECT source_id, x_pc, y_pc, z_pc, dist_pc, phot_g_mean_mag, ruwe, ra, dec "
            "FROM neighborhood WHERE " + " AND ".join(where) +
            " ORDER BY dist_pc LIMIT ?"
        )

        try:
            rows = self._conn.execute(sql, params).fetchall()
        except Exception as e2:
            print(f"[GaiaNeighborhoodLibrary] query failed: {e2}")
            return None

        n = len(rows)
        if n == 0:
            return {k: np.empty(0, dtype=t) for k, t in (
                ("source_id", np.int64), ("dist_pc", np.float32),
                ("gmag", np.float32), ("ruwe", np.float32),
                ("ra", np.float64), ("dec", np.float64),
            )} | {"xyz": np.empty((0, 3), dtype=np.float32)}

        src  = np.empty(n, dtype=np.int64)
        xyz  = np.empty((n, 3), dtype=np.float32)
        dist = np.empty(n, dtype=np.float32)
        gmag = np.empty(n, dtype=np.float32)
        ruwe = np.empty(n, dtype=np.float32)
        ra   = np.empty(n, dtype=np.float64)
        dec  = np.empty(n, dtype=np.float64)

        for i, (sid, x, y, z, d, g, r, a, dd) in enumerate(rows):
            src[i] = sid
            xyz[i, 0] = x; xyz[i, 1] = y; xyz[i, 2] = z
            dist[i] = d
            gmag[i] = np.nan if g is None else g
            ruwe[i] = np.nan if r is None else r
            ra[i]   = a
            dec[i]  = dd

        return {"source_id": src, "xyz": xyz, "dist_pc": dist,
                "gmag": gmag, "ruwe": ruwe, "ra": ra, "dec": dec}

    def load_sphere(
        self,
        max_pc: float,
        max_ruwe: Optional[float] = 1.4,
        max_gmag: Optional[float] = None,
        limit: int = 2_000_000,
    ) -> Optional[Dict[str, np.ndarray]]:
        """Back-compat shim — a spherical load_region()."""
        return self.load_region(max_pc, "sphere", max_ruwe, max_gmag, limit)

    def get_star(self, source_id: int) -> Optional[Dict]:
        keys = ("source_id", "ra", "dec", "parallax", "dist_pc", "x_pc", "y_pc",
                "z_pc", "pmra", "pmdec", "gmag", "ruwe")
        if self._tiers:
            for t in self._tiers:
                try:
                    row = t.conn.execute(
                        "SELECT source_id, ra, dec, parallax, pmra, pmdec, "
                        "phot_g_mean_mag, ruwe FROM stars WHERE source_id = ?",
                        (int(source_id),)).fetchone()
                except Exception:
                    continue
                if row is None or not row[3] or row[3] <= 0:
                    continue
                sid, ra, dec, plx, pmra, pmdec, g, ruwe = row
                d = 1000.0 / plx
                x, y, z = self._gal_xyz(np.array([ra]), np.array([dec]), np.array([d]))[0]
                return dict(zip(keys, (sid, ra, dec, plx, d, float(x), float(y), float(z),
                                       pmra, pmdec, g, ruwe)))
            if self._supp is not None:
                # A faint nearby star whose tier is not installed. near_faint is
                # keyed on parallax, so this scans it (~3M rows); it carries no
                # proper motion.
                try:
                    row = self._supp.execute(
                        "SELECT source_id, ra, dec, parallax, phot_g_mean_mag, ruwe "
                        "FROM near_faint WHERE source_id = ?", (int(source_id),)).fetchone()
                except Exception:
                    row = None
                if row:
                    sid, ra, dec, plx, g, ruwe = row
                    d = 1000.0 / plx
                    x, y, z = self._gal_xyz(np.array([ra]), np.array([dec]), np.array([d]))[0]
                    return dict(zip(keys, (sid, ra, dec, plx, d, float(x), float(y), float(z),
                                           None, None, g, ruwe)))
            return None
        if self._conn is None:
            return None
        try:
            row = self._conn.execute(
                "SELECT source_id, ra, dec, parallax, dist_pc, x_pc, y_pc, z_pc, "
                "pmra, pmdec, phot_g_mean_mag, ruwe FROM neighborhood WHERE source_id=?",
                (int(source_id),)).fetchone()
        except Exception:
            return None
        if not row:
            return None
        return dict(zip(keys, row))


_neighborhood_instance: Optional[GaiaNeighborhoodLibrary] = None


def get_neighborhood_library() -> GaiaNeighborhoodLibrary:
    global _neighborhood_instance
    if _neighborhood_instance is None:
        _neighborhood_instance = GaiaNeighborhoodLibrary()
    return _neighborhood_instance


def refresh_neighborhood_library():
    global _neighborhood_instance
    if _neighborhood_instance is not None:
        _neighborhood_instance.close()
    _neighborhood_instance = GaiaNeighborhoodLibrary()


# ══════════════════════════════════════════════════════════════════════════════
#  Migration worker  (generic — used for both spectral and astrometric moves)
# ══════════════════════════════════════════════════════════════════════════════

class _MigrateWorker(QThread):
    """
    Moves or copies installed sqlite files from src_dir to dest_dir,
    one file at a time.  Uses shutil.move/copy2 so cross-device transfers
    work correctly.
    """
    file_progress  = _Signal(int, int, str)   # files_done, files_total, current_filename
    file_done      = _Signal(str, bool)        # filename, success
    # Not "finished": that would shadow QThread.finished (see _FileDownloadWorker).
    result         = _Signal(bool, str)        # success, message
    cancelled      = _Signal()

    def __init__(self, src_dir: Path, dest_dir: Path,
                 filenames: List[str], mode: str, parent=None):
        """
        mode: 'move' | 'copy'
        filenames: list of sqlite filenames that exist in src_dir
        """
        super().__init__(parent)
        self._src      = src_dir
        self._dest     = dest_dir
        self._files    = filenames
        self._mode     = mode
        self._cancel   = False

    def cancel(self):
        self._cancel = True

    def run(self):
        total = len(self._files)
        done  = 0

        for fname in self._files:
            if self._cancel:
                self.cancelled.emit()
                return

            src  = self._src  / fname
            dest = self._dest / fname

            if not src.exists():
                done += 1
                self.file_done.emit(fname, True)
                self.file_progress.emit(done, total, fname)
                continue

            if dest.exists() and dest.stat().st_size == src.stat().st_size:
                # Already there (same size) — skip copy, remove source if moving
                if self._mode == "move":
                    try:
                        src.unlink()
                    except Exception:
                        pass
                done += 1
                self.file_done.emit(fname, True)
                self.file_progress.emit(done, total, fname)
                continue

            self.file_progress.emit(done, total, fname)
            try:
                if self._mode == "move":
                    shutil.move(str(src), str(dest))
                else:
                    shutil.copy2(str(src), str(dest))
                done += 1
                self.file_done.emit(fname, True)
                self.file_progress.emit(done, total, fname)
            except Exception as e:
                self.file_done.emit(fname, False)
                self.result.emit(
                    False,
                    self.tr("Failed on {0}:\n"
                            "{1}\n"
                            "\n"
                            "{2}/{3} files completed before the error.\n"
                            "The new location has been saved — files already transferred are accessible, and the remaining originals are still in the old location.").format(fname, e, done, total)
                )
                return

        verb = "moved" if self._mode == "move" else "copied"
        self.result.emit(True, f"{done} file(s) {verb} successfully.")


# ══════════════════════════════════════════════════════════════════════════════
#  Change-location dialog  (generic — kind-aware)
# ══════════════════════════════════════════════════════════════════════════════

class _ChangeLocationDialog(QDialog):
    """
    Asks the user where they want the library, and what to do with
    any files already installed in the current location. `kind` selects
    which singleton/settings-key pair to update: "spectral" or "astro".
    """
    def __init__(self, current_dir: Path, installed_files: List[str],
                 kind: str = "spectral", parent=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Change Library Location"))
        self.setWindowFlag(Qt.WindowType.Window, True)
        self.setModal(True)
        self.setMinimumWidth(520)

        self._kind         = kind
        self._current_dir  = current_dir
        self._installed    = installed_files   # filenames present on disk
        self._chosen_dir   = current_dir
        self._chosen_mode  = "move"            # 'move' | 'copy' | 'switch'

        v = QVBoxLayout(self)
        v.setSpacing(12)

        # Current path
        v.addWidget(QLabel(self.tr("<b>Current location:</b>")))
        cur_lbl = QLabel(str(current_dir))
        cur_lbl.setStyleSheet("color:#6688aa; font-family:monospace; font-size:11px;")
        cur_lbl.setWordWrap(True)
        v.addWidget(cur_lbl)

        # New path picker
        v.addWidget(QLabel(self.tr("<b>New location:</b>")))
        path_row = QHBoxLayout()
        self._path_edit = QLineEdit(str(current_dir))
        self._path_edit.setReadOnly(True)
        self._path_edit.setStyleSheet(
            "background:#12121f; color:#ddd; border:1px solid #334; "
            "border-radius:3px; padding:3px 6px; font-family:monospace;")
        path_row.addWidget(self._path_edit, 1)
        btn_browse = QPushButton(self.tr("Browse…"))
        btn_browse.setFixedWidth(80)
        btn_browse.clicked.connect(self._browse)
        path_row.addWidget(btn_browse)
        v.addLayout(path_row)

        # Migration options (only shown when there are installed files)
        if installed_files:
            size_mb = sum(
                (current_dir / f).stat().st_size / (1024 * 1024)
                for f in installed_files
                if (current_dir / f).exists()
            )
            size_str = (f"{size_mb/1024:.1f} GB" if size_mb >= 1024
                        else f"{size_mb:.0f} MB")

            v.addWidget(QLabel(
                self.tr("<b>What to do with {0} installed file(s) ({1})?</b>").format(len(installed_files), size_str)))

            self._rdo_move   = QRadioButton(
                self.tr("Move files to new location  (recommended — frees space on old drive)"))
            self._rdo_copy   = QRadioButton(
                self.tr("Copy files  (keep originals — useful as backup)"))
            self._rdo_switch = QRadioButton(
                self.tr("Just switch pointer  (leave files where they are)"))
            self._rdo_switch.setToolTip(self.tr(
                "SASpro then looks only in the new folder: files left in the old one are not used "
                "until you move them there yourself."))
            self._rdo_move.setChecked(True)

            grp = QButtonGroup(self)
            for rdo in (self._rdo_move, self._rdo_copy, self._rdo_switch):
                grp.addButton(rdo)
                v.addWidget(rdo)

            self._rdo_move.toggled.connect(self._update_mode)
            self._rdo_copy.toggled.connect(self._update_mode)
            self._rdo_switch.toggled.connect(self._update_mode)
        else:
            # Nothing installed — no files to move
            self._rdo_move   = None
            self._rdo_copy   = None
            self._rdo_switch = None
            self._chosen_mode = "switch"
            v.addWidget(QLabel(
                self.tr("No files installed yet — new downloads will go to the chosen folder.")))

        #sasprogress bar (hidden until migration starts)
        self._prog_label = QLabel("")
        self._prog_label.setStyleSheet("color:#aaa; font-size:11px;")
        self._prog_label.setVisible(False)
        v.addWidget(self._prog_label)

        self._prog_bar = QProgressBar()
        self._prog_bar.setTextVisible(True)
        self._prog_bar.setVisible(False)
        self._prog_bar.setStyleSheet("""
            QProgressBar {
                border:1px solid #333; border-radius:3px;
                background:#0a0a18; color:#aaa;
                text-align:center; font-size:10px;
            }
            QProgressBar::chunk { background:#4466cc; border-radius:2px; }
        """)
        v.addWidget(self._prog_bar)

        # Buttons
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self._btn_ok     = QPushButton(self.tr("Apply"))
        self._btn_ok.setFixedWidth(90)
        self._btn_ok.clicked.connect(self._apply)
        self._btn_cancel = QPushButton(self.tr("Cancel"))
        self._btn_cancel.setFixedWidth(90)
        self._btn_cancel.clicked.connect(self.reject)
        btn_row.addWidget(self._btn_ok)
        btn_row.addWidget(self._btn_cancel)
        v.addLayout(btn_row)

        self._worker: Optional[_MigrateWorker] = None

    def _browse(self):
        chosen = QFileDialog.getExistingDirectory(
            self, self.tr("Choose Library Folder"), str(self._chosen_dir))
        if chosen:
            self._chosen_dir = Path(chosen)
            self._path_edit.setText(chosen)

    def _update_mode(self):
        if self._rdo_move and self._rdo_move.isChecked():
            self._chosen_mode = "move"
        elif self._rdo_copy and self._rdo_copy.isChecked():
            self._chosen_mode = "copy"
        else:
            self._chosen_mode = "switch"

    def _apply(self):
        dest = self._chosen_dir

        if dest == self._current_dir:
            self.accept()
            return

        try:
            dest.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            QMessageBox.critical(self, self.tr("Error"),
                                self.tr("Could not create directory:\n{0}").format(e))
            return

        # ── Close the relevant open SQLite connections before touching files ──
        # Windows locks open sqlite files; close the right singleton first.
        if self._kind == "spectral":
            global _library_instance
            if _library_instance is not None:
                try:
                    _library_instance.close()
                except Exception:
                    pass
                _library_instance = None
            set_library_dir(dest)
        else:
            global _astro_library_instance
            if _astro_library_instance is not None:
                try:
                    _astro_library_instance.close()
                except Exception:
                    pass
                _astro_library_instance = None
            set_astro_library_dir(dest)
        # ─────────────────────────────────────────────────────────────────────

        if self._chosen_mode == "switch" or not self._installed:
            self.accept()
            return

        # Start migration worker
        self._btn_ok.setEnabled(False)
        self._btn_cancel.setText(self.tr("Cancel Migration"))
        self._prog_label.setVisible(True)
        self._prog_bar.setVisible(True)
        self._prog_bar.setMaximum(len(self._installed))
        self._prog_bar.setValue(0)

        self._worker = _MigrateWorker(
            self._current_dir, dest,
            self._installed, self._chosen_mode,
            parent=None,
        )
        self._worker.file_progress.connect(self._on_file_progress)
        self._worker.result.connect(self._on_finished)
        self._worker.cancelled.connect(self._on_cancelled)
        self._btn_cancel.clicked.disconnect()
        self._btn_cancel.clicked.connect(self._cancel_migration)
        self._worker.start()

    def _cancel_migration(self):
        if self._worker:
            self._worker.cancel()

    def _on_file_progress(self, done: int, total: int, fname: str):
        self._prog_bar.setValue(done)
        self._prog_bar.setFormat(self.tr("{0}/{1} files").format(done, total))
        self._prog_label.setText(self.tr("Moving: {0}").format(fname) if self._chosen_mode == 'move'
                                 else self.tr("Copying: {0}").format(fname))

    def _on_finished(self, ok: bool, msg: str):
        if self._worker:
            self._worker.wait()
        self._worker = None

        if ok:
            self.accept()
        else:
            QMessageBox.warning(self, self.tr("Migration Incomplete"), msg)
            # Still accept — the new path is already saved, partial migration is valid
            self.accept()

    def _on_cancelled(self):
        if self._worker:
            self._worker.wait()
        self._worker = None
        # New path is already saved; files transferred so far are usable
        QMessageBox.information(
            self, self.tr("Migration Cancelled"),
            self.tr("Migration was cancelled. The library location has been updated — "
            "files that were already transferred are accessible at the new location. "
            "Remaining files are still in the old location and will be skipped by SASpro.")
        )
        self.accept()

    def reject(self):
        # Esc / title-bar close while files are moving: keep the dialog and its
        # progress up. Cancelling here would strand the rest of the library in
        # the old folder; "Cancel Migration" is the deliberate way to do that.
        if self._worker is not None and self._worker.isRunning():
            return
        super().reject()

    def chosen_dir(self) -> Path:
        return self._chosen_dir


# ══════════════════════════════════════════════════════════════════════════════
#  Download workers  (generic — kind selects the download base URL)
# ══════════════════════════════════════════════════════════════════════════════

# ── TLS and integrity for the library downloads ──────────────────────────
# There is exactly ONE source for these files. A user whose machine cannot
# verify its certificate has no second mirror to fall back to -- the feature
# is simply unavailable to them until they fetch 10 GB by hand in a browser.
# That asymmetry is what makes the fallback below worth having here: refusing
# the download protects nobody, it just ends the feature.
#
# What makes it defensible is that the CONTENT is verified independently of
# the transport, by _verify_sqlite_download. TLS here is protecting a public
# astronomical catalogue from tampering, not a credential -- nothing is sent
# but a GET -- so a length-checked, format-checked file over an unverified
# channel is a sound trade. A silently truncated or substituted one would not
# be, which is why that check is not optional and runs on every download,
# verified channel or not.
_SSL_INSECURE_HOSTS: set = set()


def _gaia_ssl_context(insecure: bool = False):
    """TLS context for a library download.

    certifi first: the usual cause of CERTIFICATE_VERIFY_FAILED is a missing
    trust store rather than a hostile network -- see ssl_bootstrap, which
    fixes it process-wide -- and trying certifi explicitly keeps verification
    intact in the common case instead of giving it up.
    """
    import ssl
    if insecure:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        return ctx
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def _is_cert_failure(exc) -> bool:
    """A certificate problem specifically, not any old network error.

    A refused connection, a DNS failure or a timeout must keep raising:
    retrying those unverified would just fail twice and blame the wrong
    thing.
    """
    import ssl
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, ssl.SSLCertVerificationError):
            return True
        if isinstance(exc, ssl.SSLError) and "CERTIFICATE_VERIFY" in str(exc):
            return True
        exc = getattr(exc, "reason", None) or getattr(exc, "__cause__", None)
    return False


def _gaia_urlopen(url: str, timeout: float = 7200, headers: Optional[dict] = None):
    """urlopen for a library file, retrying unverified on a cert failure.

    Per host and per session, so one warning is printed rather than one per
    file, and so a failure on the download host does not disarm anything
    else. Nothing is remembered to disk.
    """
    import urllib.parse
    host = urllib.parse.urlsplit(url).netloc.lower()
    req = Request(url, headers={"User-Agent": "SASpro-GaiaLibrary/1.0",
                                **(headers or {})})

    insecure = host in _SSL_INSECURE_HOSTS
    try:
        return urlopen(req, timeout=timeout,
                       context=_gaia_ssl_context(insecure))
    except Exception as e:
        if insecure or not _is_cert_failure(e):
            raise
        _SSL_INSECURE_HOSTS.add(host)
        print(f"[GaiaLibrary] WARNING: {host} failed certificate "
              f"verification ({type(e).__name__}: {str(e)[:120]}). "
              f"Retrying UNVERIFIED -- the downloaded file is still "
              f"length- and format-checked before it is kept.")
        return urlopen(req, timeout=timeout, context=_gaia_ssl_context(True))


_SQLITE_MAGIC = b"SQLite format 3\x00"


def _verify_sqlite_download(tmp, done: int, total: int) -> None:
    """Check the bytes before they are allowed to become a database.

    Two failures this catches that a rename could not:

    1. TRUNCATION. The old code renamed the temp file the moment the socket
       stopped yielding bytes, which a dropped connection looks exactly like.
       A half-written .sqlite opens fine and answers queries -- it simply has
       no rows past the cut, so the symptom is a plate solve that cannot find
       enough stars in half the sky, days later and nowhere near the cause.

    2. SOMETHING THAT IS NOT A DATABASE. A captive portal, a proxy error
       page or a B2 error document saved under the database's own name.

    Raises IOError with something a user can act on. The caller already
    deletes the temp file on any exception.
    """
    import sqlite3

    if total and done != total:
        raise IOError(
            f"download incomplete: got {done:,} of {total:,} bytes "
            f"({done / max(total, 1) * 100.0:.1f}%). The connection dropped "
            f"before the file finished. Retry -- completed files are skipped."
        )

    try:
        with open(tmp, "rb") as _f:
            head = _f.read(len(_SQLITE_MAGIC))
    except Exception as e:
        raise IOError(f"could not read the downloaded file back: {e}")

    if head != _SQLITE_MAGIC:
        raise IOError(
            "the downloaded file is not a SQLite database (it begins "
            f"{head[:16]!r}). A proxy or captive-portal error page saved "
            "under the database's name is the usual cause -- check whether "
            "the network needs a sign-in, then retry."
        )

    # Page 1 only; this does not scan a 10 GB file.
    #
    # Use immutable=1, not mode=ro. The XP spectral libraries ship in WAL
    # journal mode; mode=ro then tries to create a -shm sidecar next to the
    # freshly downloaded .tmp and fails with "unable to open database file"
    # even though the bytes are fine. immutable=1 reads the file as a frozen
    # snapshot and needs no sidecars — which is exactly what a download
    # check wants. sqlite_uri keeps a mapped drive's letter: Path.resolve()
    # turned H:\ into \\192.168.x.x\share, which SQLite rejected as a URI
    # host ("invalid uri authority") and every network-drive download failed.
    try:
        _uri = sqlite_uri(tmp, "immutable=1")
        _cn = sqlite3.connect(_uri, uri=True)
        try:
            _cn.execute("PRAGMA schema_version").fetchone()
        finally:
            _cn.close()
    except sqlite3.DatabaseError as e:
        raise IOError(f"the downloaded database will not open: {e}")
    except Exception:
        # A sandbox that forbids the URI form is not the download's fault.
        pass


# ── Resumable library downloads ───────────────────────────────────────────────
#
# DR4 astrometric tiers run to ~18 GB each. Restarting one from byte zero
# because a connection dropped at 90 % is the difference between an install
# that finishes and one that never does on a flaky line, so a dropped
# transfer leaves its .tmp in place and the next attempt -- in the same
# Install, or a later one -- asks for the remaining bytes with a Range
# request.
#
# Appending is only safe onto the SAME upload. Library files are replaced
# under their own names (a DR3 tier by its DR4 namesake), and a DR3 head
# spliced onto a DR4 tail is a database that opens and answers wrongly. So a
# sidecar next to the .tmp records the server's identity for the file (B2's
# x-bz-file-id names one upload exactly; ETag or Last-Modified elsewhere) and
# a resume that comes back under any other identity starts over. When the
# server publishes a SHA-1 (every address in LIBRARY_DOWNLOAD_BASES does),
# the finished file is checked against it, and a matching SHA-1 also lets a
# partial from one address resume from another.

_RESUME_ATTEMPTS = 6        # per file, within one Install
_STALL_TIMEOUT_S = 120      # a read that waits this long is a dropped line

# An address that did not answer at all (name lookup, refused, timed out)
# goes to the back of the list for a while, so a blocked first address costs
# one wait per session rather than one per file.
_HOST_DEMOTE_S = 600
_host_failed_at: Dict[str, float] = {}


def _url_host(url: str) -> str:
    from urllib.parse import urlsplit
    return urlsplit(url).netloc


def _order_mirrors(urls: List[str]) -> List[str]:
    now = time.monotonic()

    def _demoted(u):
        t = _host_failed_at.get(_url_host(u))
        return t is not None and now - t < _HOST_DEMOTE_S
    return [u for u in urls if not _demoted(u)] + [u for u in urls if _demoted(u)]


def _resume_sidecar(dest: Path) -> Path:
    return dest.with_name(dest.name + ".resume.json")


def _discard_partial_download(dest: Path) -> None:
    """Remove a file's .tmp and its resume sidecar, if any."""
    for p in (dest.with_suffix(".tmp"), _resume_sidecar(dest)):
        try:
            p.unlink(missing_ok=True)
        except Exception:
            pass


# An Update downloads a newer release of a file that is installed, and usually
# open, beside it as <name>.new; Windows will not replace a file SQLite holds.
# The dialog swaps it in when the file finishes, after closing SASpro's own
# handles. One some running tool still holds stays pending, and every library
# applies pending swaps before it opens anything.
_UPDATE_SUFFIX = ".new"


def _update_path(dest: Path) -> Path:
    return dest.with_name(dest.name + _UPDATE_SUFFIX)


def _apply_pending_updates(lib_dir: Path, pattern: str, quiet: bool = False) -> List[str]:
    """Swap in finished Update downloads matching `pattern` + '.new'.
    Returns the names still pending (their old file is in use)."""
    left = []
    try:
        pending = sorted(Path(lib_dir).glob(pattern + _UPDATE_SUFFIX))
    except Exception:
        return left
    for new in pending:
        dest = new.with_name(new.name[: -len(_UPDATE_SUFFIX)])
        try:
            os.replace(new, dest)
            print(f"[GaiaLibrary] updated {dest.name}")
        except OSError as e:
            left.append(dest.name)
            if not quiet:
                print(f"[GaiaLibrary] {dest.name}: update still pending ({e})")
    return left


def _file_release(path: Path) -> Optional[str]:
    """Gaia release of a library file, read from its metadata; None if unreadable."""
    try:
        conn = sqlite3.connect(sqlite_uri(path, "mode=ro&immutable=1"), uri=True)
        try:
            return release_of_connection(conn)
        finally:
            conn.close()
    except Exception:
        return None


def _release_older(rel: Optional[str], than: Optional[str]) -> bool:
    """True when Gaia release `rel` predates `than` ('DR3' before 'DR4')."""
    a, b = normalize_release(rel), normalize_release(than)
    return bool(a and b) and int(a[2:]) < int(b[2:])


def outdated_groups() -> List[Tuple[str, "GroupDef", int, List[str]]]:
    """(kind, group, outdated file count, their releases) for each installed
    group holding files from an older Gaia release than SASpro offers: the
    rows that show Update. kind is "spectral" or "astro". Reads each file's
    own metadata and opens no library, so it can run on a worker thread
    (Help > Check for Updates, gui/data_updates.py). Same rule as
    GaiaDatabaseDialog._outdated_files."""
    out = []
    for kind, defs, get_dir in (("spectral", GROUP_DEFS, get_library_dir),
                                ("astro", ASTRO_GROUP_DEFS, get_astro_library_dir)):
        try:
            lib_dir = get_dir()
        except Exception:
            continue
        for g in defs:
            if g.legacy:
                continue
            old = []
            for f in g.filenames:
                p = lib_dir / f
                if not p.exists() or _update_path(p).exists():
                    continue
                rel = _file_release(p)
                if _release_older(rel, g.release):
                    old.append(rel)
            if old:
                out.append((kind, g, len(old), sorted(set(old))))
    return out


def _server_file_identity(headers) -> str:
    for k in ("x-bz-file-id", "ETag", "Last-Modified"):
        v = headers.get(k)
        if v:
            return f"{k}:{v}"
    return ""


def _server_sha1(headers) -> str:
    # gaia-dr4 Worker; Backblaze f005 (small, large files); Backblaze s3 address
    for k in ("X-Content-SHA1", "x-bz-content-sha1", "x-bz-info-large_file_sha1",
              "x-amz-meta-large_file_sha1"):
        v = (headers.get(k) or "").strip().lower()
        if v.startswith("unverified:"):
            v = v[len("unverified:"):]
        if len(v) == 40 and all(c in "0123456789abcdef" for c in v):
            return v
    return ""


def _http_retryable(exc) -> bool:
    """Worth another attempt: a dropped or stalled line, or a busy server.
    Not a 404 or 403 -- those answer the same way every time -- and not a
    full disk, which no amount of waiting fixes."""
    import errno
    import http.client
    if isinstance(exc, HTTPError):
        return exc.code in (408, 425, 429) or exc.code >= 500
    if getattr(exc, "errno", None) == errno.ENOSPC:
        return False
    return isinstance(exc, (OSError, http.client.HTTPException))


class _RetryDownload(Exception):
    """One attempt failed in a way the next attempt may not."""


class _DownloadCancelled(Exception):
    pass


def _download_failure_kind(exc) -> Tuple[str, Optional[int]]:
    """
    What ended a library download, so the dialog can say it in plain words
    and suggest fixes. Returns (kind, http_code):

        dns        the server's name did not resolve (WinError 11001)
        refused    something turned the connection away (WinError 10061)
        timeout    no answer, or the line went quiet (WinError 10060)
        offline    no route to the internet at all
        http       the server answered with an error status (http_code)
        disk_full  no room left in the library folder
        no_write   the library folder cannot be written to
        ""         anything else: the raw error is shown as it was

    Three user reports in one week (Dec 2026) were the first three, each
    shown as a raw urlopen error. Reads the whole chain: the final IOError
    (from), the attempt's _RetryDownload (args[0]) and a URLError's reason.
    """
    import errno
    import re
    import socket

    chain, seen, e = [], set(), exc
    while isinstance(e, BaseException) and id(e) not in seen:
        seen.add(id(e))
        chain.append(e)
        nxt = e.__cause__ or e.__context__
        if nxt is None and isinstance(e, _RetryDownload) and e.args:
            nxt = e.args[0]
        if nxt is None and isinstance(e, URLError):
            nxt = getattr(e, "reason", None)
        e = nxt

    for x in chain:
        if isinstance(x, HTTPError):
            return "http", int(x.code)
    text = " | ".join(str(x) for x in chain).lower()
    codes = {int(c) for c in re.findall(r"(?:errno|winerror)\s+(-?\d+)", text)}
    codes |= {int(w) for x in chain for w in (getattr(x, "winerror", None),) if w}

    def has(*types):
        return any(isinstance(x, types) for x in chain)

    if (has(socket.gaierror) or codes & {11001, 11002, 11003, 11004}
            or any(s in text for s in ("getaddrinfo", "name or service not known",
                                       "nodename nor servname",
                                       "temporary failure in name resolution",
                                       "no address associated"))):
        return "dns", None
    if (has(ConnectionRefusedError) or codes & {10061}
            or "connection refused" in text or "actively refused" in text):
        return "refused", None
    if (codes & {10051, 10065} or "network is unreachable" in text
            or "no route to host" in text):
        return "offline", None
    if (any(getattr(x, "errno", None) == errno.ENOSPC for x in chain)
            or codes & {112, 39} or "no space left" in text
            or "not enough space on the disk" in text):
        return "disk_full", None
    if (codes & {5} and has(PermissionError)) or (
            has(PermissionError) and not any(getattr(x, "winerror", None) for x in chain)):
        return "no_write", None
    if (has(TimeoutError, socket.timeout, ConnectionResetError, ConnectionAbortedError)
            or codes & {10060, 10054, 10053} or "timed out" in text
            or "connection dropped" in text):
        return "timeout", None
    return "", None


def _download_library_file(urls, dest: Path, on_progress, is_cancelled) -> bool:
    """Download one file to dest through dest.tmp, resuming a dropped transfer.

    urls is the file's address, or its addresses in order of preference (see
    LIBRARY_DOWNLOAD_BASES): each attempt takes the first that answers.
    on_progress(done_bytes, total_bytes) is called per chunk; is_cancelled()
    is polled per chunk and during back-off. Returns False when cancelled
    (the partial file is deleted: the user stopped it). Raises IOError when
    the file cannot be had from any address; a partial file the next Install
    can resume is kept in that case.
    """
    import hashlib
    import json
    import re

    urls  = [urls] if isinstance(urls, str) else list(urls)
    tmp   = dest.with_suffix(".tmp")
    side  = _resume_sidecar(dest)
    chunk = 1024 * 1024
    partial_hash = {}       # bytes on disk -> their SHA-1 so far, hashed once

    def _saved():
        # Only a partial of one of THESE addresses: the same name at another
        # address (a DR3 bucket root) is another file.
        try:
            s = json.loads(side.read_text(encoding="utf-8"))
            if s.get("url") in urls and s.get("id") and tmp.exists():
                return s
        except Exception:
            pass
        return None

    def _check_cancel():
        if is_cancelled():
            raise _DownloadCancelled()

    def _hash_partial(have: int, total: int):
        # The bytes already on disk go into the hash first, so the finished
        # file is checked whole, not just its tail. Kept for the next
        # address: re-reading a 14 GB partial per address would be slow.
        if have in partial_hash:
            return partial_hash[have].copy()
        h = hashlib.sha1()
        with open(tmp, "rb") as f:
            pos = 0
            while pos < have:
                _check_cancel()
                buf = f.read(min(chunk * 8, have - pos))
                if not buf:
                    break
                h.update(buf)
                pos += len(buf)
                on_progress(pos, total)
        if pos == have:
            partial_hash.clear()
            partial_hash[have] = h.copy()
        return h

    def _fetch(url):
        """One try at one address. Returns (done, total, sha1, hasher)."""
        saved = _saved()
        have  = tmp.stat().st_size if saved else 0
        saved_total = int((saved or {}).get("total") or 0)
        hasher = _hash_partial(have, saved_total) if have else hashlib.sha1()
        if have and have == saved_total:
            # Every byte arrived last time; only the check and rename did not.
            return have, have, saved.get("sha1", ""), hasher

        try:
            resp = _gaia_urlopen(url, timeout=_STALL_TIMEOUT_S,
                                 headers={"Range": f"bytes={have}-"} if have else None)
        except HTTPError as e:
            if e.code == 416 and have:
                # "Range not satisfiable": the partial is no prefix of this file.
                _discard_partial_download(dest)
                raise _RetryDownload(e)
            if _http_retryable(e):
                raise _RetryDownload(e)
            raise IOError(f"HTTP {e.code} {e.reason}") from e
        except Exception as e:
            if _http_retryable(e):
                raise _RetryDownload(e)
            raise

        try:
            with resp:
                status = getattr(resp, "status", None) or resp.getcode()
                ident  = _server_file_identity(resp.headers)
                sha1   = _server_sha1(resp.headers)
                if have and status == 206:
                    m = re.match(r"bytes\s+(\d+)-\d+/(\d+)",
                                 resp.headers.get("Content-Range", "") or "")
                    # The same file: the same upload, or -- from another
                    # address, whose identity differs -- the same SHA-1.
                    same = ident == saved.get("id") or (sha1 and sha1 == saved.get("sha1"))
                    if not m or int(m.group(1)) != have or not same:
                        # A different upload now (or a reply we cannot line up
                        # with the partial): start this file over.
                        _discard_partial_download(dest)
                        raise _RetryDownload("the file on the server changed")
                    total = int(m.group(2))
                    sha1  = sha1 or saved.get("sha1", "")
                    mode  = "ab"
                else:
                    # The whole file: a fresh start, or a server that ignores Range.
                    have   = 0
                    hasher = hashlib.sha1()
                    total  = int(resp.headers.get("Content-Length", 0) or 0)
                    mode   = "wb"
                if ident and total:
                    side.write_text(json.dumps({"url": url, "id": ident,
                                                "total": total, "sha1": sha1}),
                                    encoding="utf-8")
                else:
                    side.unlink(missing_ok=True)    # nothing to resume against safely

                done = have
                with open(tmp, mode) as f:
                    while True:
                        _check_cancel()
                        buf = resp.read(chunk)
                        if not buf:
                            break
                        f.write(buf)
                        hasher.update(buf)
                        done += len(buf)
                        on_progress(done, total)
        except (_RetryDownload, _DownloadCancelled):
            raise
        except Exception as e:
            if _http_retryable(e):
                raise _RetryDownload(e)
            raise

        if total and done < total:
            # The socket stopped yielding bytes early: a dropped line.
            raise _RetryDownload(f"connection dropped at {done:,} of {total:,} bytes")
        return done, total, sha1, hasher

    if _saved() is None:
        _discard_partial_download(dest)

    tried = {"others": ""}      # the other addresses' errors, for the message

    def _try_addresses():
        """One attempt: each address in turn until one delivers. Raises
        _RetryDownload when some address may answer later, else the error to
        report: the first address's own, unless that was a 404 (a file the
        mirror lacks is not the user's problem) and another said more."""
        errors = []             # (url, exception, retryable)
        for url in _order_mirrors(urls):
            size_before = tmp.stat().st_size if tmp.exists() else 0
            try:
                result = _fetch(url)
            except _DownloadCancelled:
                raise
            except Exception as e:
                errors.append((url, e, isinstance(e, _RetryDownload)))
                got_bytes = (tmp.stat().st_size if tmp.exists() else 0) > size_before
                if not got_bytes and _download_failure_kind(e)[0] in (
                        "dns", "refused", "timeout", "offline"):
                    _host_failed_at[_url_host(url)] = time.monotonic()
                if len(urls) > 1:
                    print(f"[GaiaLibrary] {dest.name}: {_url_host(url)} failed: {e}")
                continue
            if len(urls) > 1:
                print(f"[GaiaLibrary] {dest.name}: from {_url_host(url)}")
            return result

        errors.sort(key=lambda t: urls.index(t[0]))
        main = next((t for t in errors if _download_failure_kind(t[1]) != ("http", 404)),
                    errors[0])
        tried["others"] = "; ".join(f"{_url_host(u)}: {e}" for u, e, _ in errors
                                    if u != main[0])
        if any(retry for _, _, retry in errors):
            raise main[1] if main[2] else _RetryDownload(main[1])
        if not tried["others"]:
            raise main[1]
        raise IOError(f"{main[1]} (also tried {tried['others']})") from main[1]

    last_err = None
    try:
        for attempt in range(_RESUME_ATTEMPTS):
            if attempt:
                end = time.monotonic() + min(60, 5 * 2 ** (attempt - 1))
                while time.monotonic() < end:
                    _check_cancel()
                    time.sleep(0.1)
            try:
                done, total, sha1, hasher = _try_addresses()
            except _RetryDownload as e:
                last_err = e
                continue

            try:
                _verify_sqlite_download(tmp, done, total)
                if sha1 and hasher.hexdigest() != sha1:
                    raise IOError("the downloaded file does not match the server's "
                                  "SHA-1. Retry -- it downloads again from the start.")
            except Exception:
                _discard_partial_download(dest)
                raise
            os.replace(tmp, dest)
            side.unlink(missing_ok=True)
            return True
    except _DownloadCancelled:
        _discard_partial_download(dest)
        return False

    also = f" (also tried {tried['others']})" if tried["others"] else ""
    raise IOError(
        f"{last_err}{also} (gave up after {_RESUME_ATTEMPTS} attempts). "
        + ("Retry -- the download resumes where it stopped."
           if _saved() is not None else "Retry -- completed files are skipped.")
    ) from last_err                     # _download_failure_kind reads the chain


class _FileDownloadWorker(QThread):
    progress  = _Signal(int, int, str)
    # Not "finished": that name would shadow QThread.finished, which fires only
    # after run() returns; this one is emitted from inside run().
    result    = _Signal(bool, str)
    cancelled = _Signal()

    def __init__(self, url: str, dest: Path, parent=None):
        super().__init__(parent)
        self._url    = url
        self._dest   = dest
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        tmp = self._dest.with_suffix(".tmp")
        try:
            with _gaia_urlopen(self._url, timeout=7200) as resp:
                total = int(resp.headers.get("Content-Length", 0))
                done  = 0
                chunk = 1024 * 1024

                with open(tmp, "wb") as f:
                    while True:
                        if self._cancel:
                            f.close()
                            tmp.unlink(missing_ok=True)
                            self.cancelled.emit()
                            return
                        buf = resp.read(chunk)
                        if not buf:
                            break
                        f.write(buf)
                        done += len(buf)
                        pct      = int(done / total * 100) if total else 0
                        done_mb  = done  / (1024 * 1024)
                        total_mb = total / (1024 * 1024)
                        self.progress.emit(
                            done, total,
                            f"{self._dest.name}  {done_mb:.0f}/{total_mb:.0f} MB  ({pct}%)"
                        )

            _verify_sqlite_download(tmp, done, total)
            tmp.rename(self._dest)
            self.result.emit(True, self._dest.name)
        except Exception as e:
            tmp.unlink(missing_ok=True)
            self.result.emit(False, str(e))


class _GroupDownloadWorker(QThread):
    file_progress  = _Signal(float, float, str)
    file_done      = _Signal(str, bool)
    group_progress = _Signal(int, int)
    group_finished = _Signal(bool, str)
    cancelled      = _Signal()

    def __init__(self, group: GroupDef, missing: List[str],
                 dest_dir: Path, download_bases=LIBRARY_DOWNLOAD_BASES,
                 parent=None):
        super().__init__(parent)
        self._group         = group
        self._missing       = missing
        self._dir           = dest_dir
        # addresses in order of preference; one base string also works
        self._download_bases = ([download_bases] if isinstance(download_bases, str)
                                else list(download_bases))
        self._cancel        = False
        # Set when a file fails: what the dialog needs to explain it and to
        # offer the file's link (file, url, error, done, total).
        self.failure: Optional[dict] = None

    def cancel(self):
        self._cancel = True

    def run(self):
        total_files = len(self._missing)
        done_files  = 0
        n_updates   = 0

        for fname in self._missing:
            if self._cancel:
                self.cancelled.emit()
                return

            urls = [b + fname for b in self._download_bases]
            url  = urls[0]          # the one offered for a browser download
            dest = self._dir / fname
            if dest.exists():
                # An Update: the installed file is open; the dialog swaps
                # <name>.new in on file_done.
                dest = _update_path(dest)
                n_updates += 1

            def _progress(done, total, _n=done_files + 1, _f=fname):
                pct      = int(done / total * 100) if total else 0
                done_mb  = done  / (1024 * 1024)
                total_mb = total / (1024 * 1024)
                self.file_progress.emit(
                    done_mb, total_mb,
                    f"[{_n}/{total_files}]  {_f}\n"
                    f"{done_mb:.0f} / {total_mb:.0f} MB  ({pct}%)"
                )

            try:
                # Resumes a .tmp a dropped connection left behind; the partial
                # file survives a failure here so Resume Download picks it up.
                if not _download_library_file(urls, dest, _progress,
                                              lambda: self._cancel):
                    self.cancelled.emit()
                    return
                done_files += 1
                self.file_done.emit(fname, True)
                self.group_progress.emit(done_files, total_files)

            except Exception as e:
                self.failure = {"file": fname, "url": url, "error": e,
                                "done": done_files, "total": total_files}
                self.file_done.emit(fname, False)
                self.group_finished.emit(
                    False,
                    self.tr("Failed to download {0}:\n"
                            "{1}\n"
                            "\n"
                            "{2}/{3} files completed before failure.").format(fname, e, done_files, total_files)
                )
                return

        if total_files and n_updates == total_files:
            msg = (self.tr("{0} updated to Gaia {1} ({2} files).") if total_files != 1
                   else self.tr("{0} updated to Gaia {1} ({2} file)."))
            self.group_finished.emit(
                True, msg.format(_tr(self._group.label), self._group.release, total_files))
            return
        self.group_finished.emit(
            True,
            (self.tr("{0} installed successfully ({1} files).") if total_files != 1
             else self.tr("{0} installed successfully ({1} file)."))
            .format(_tr(self._group.label), total_files)
        )


# ══════════════════════════════════════════════════════════════════════════════
#  Spectrum viewer widget  (unchanged)
# ══════════════════════════════════════════════════════════════════════════════

class SpectrumViewerWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        _m = _mpl()
        if _m:
            Figure, FigureCanvas = _m
            self._fig    = Figure(figsize=(6, 3), facecolor="#1a1a2e")
            self._ax     = self._fig.add_subplot(111)
            self._canvas = FigureCanvas(self._fig)
            self._canvas.setMinimumHeight(220)
            layout.addWidget(self._canvas)
            self._draw_empty()
        else:
            lbl = QLabel(self.tr("matplotlib required for spectrum viewer"))
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(lbl)

        self._info_lbl = QLabel("")
        self._info_lbl.setStyleSheet("color: #aaa; font-size: 11px;")
        self._info_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._info_lbl)

    def _draw_empty(self):
        if not _mpl():
            return
        self._ax.clear()
        self._ax.set_facecolor("#1a1a2e")
        self._ax.text(0.5, 0.5, self.tr("No spectrum loaded"),
                      transform=self._ax.transAxes,
                      ha="center", va="center", color="#555", fontsize=12,
                      usetex=False)
        self._ax.set_xticks([])
        self._ax.set_yticks([])
        for sp in self._ax.spines.values():
            sp.set_color("#333")
        try:
            self._fig.tight_layout(pad=0.5)
        except Exception:
            pass
        self._canvas.draw()

    def show_spectrum(self, spectrum: CalibratedSpectrum, title: str = ""):
        if not _mpl():
            return
        wl   = spectrum.wavelengths
        flux = spectrum.flux

        self._ax.clear()
        self._ax.set_facecolor("#1a1a2e")
        self._fig.patch.set_facecolor("#1a1a2e")

        bp = wl <= 680
        rp = wl >= 640

        if np.any(bp):
            self._ax.fill_between(wl[bp], flux[bp], alpha=0.25, color="#5599ff")
            self._ax.plot(wl[bp], flux[bp], color="#88bbff", lw=1.2)
        if np.any(rp):
            self._ax.fill_between(wl[rp], flux[rp], alpha=0.25, color="#ff6644")
            self._ax.plot(wl[rp], flux[rp], color="#ffaa88", lw=1.2)

        if spectrum.flux_error is not None:
            self._ax.fill_between(wl,
                                  flux - spectrum.flux_error,
                                  flux + spectrum.flux_error,
                                  alpha=0.12, color="#ffffff")

        self._ax.set_xlabel(self.tr("Wavelength (nm)"), color="#aaa", fontsize=9)
        self._ax.set_ylabel(self.tr("Flux (W nm⁻¹ m⁻²)"), color="#aaa", fontsize=9)
        self._ax.tick_params(colors="#888", labelsize=8)
        for sp in self._ax.spines.values():
            sp.set_color("#333")
        self._ax.set_xlim(330, 1030)
        if title:
            self._ax.set_title(title, color="#ccc", fontsize=9, pad=4)

        self._fig.tight_layout(pad=0.5)
        self._canvas.draw()

        peak_wl = float(wl[np.argmax(flux)])
        self._info_lbl.setText(
            self.tr("source_id: {0}   peak: {1:.0f} nm   flux: {2:.2e} – {3:.2e}").format(spectrum.source_id, peak_wl, float(np.min(flux)), float(np.max(flux)))
        )

    def clear(self):
        self._draw_empty()
        self._info_lbl.setText("")


# ══════════════════════════════════════════════════════════════════════════════
#  Group row widget  (generic — unit_label swaps "spectra" / "stars" in text)
# ══════════════════════════════════════════════════════════════════════════════

class _GroupRowWidget(QFrame):
    install_requested = _Signal(str)
    remove_requested  = _Signal(str)
    browse_requested  = _Signal(str)

    def __init__(self, status: GroupStatus, parent=None):
        super().__init__(parent)
        self._key = status.group.key
        self._build_ui()
        self.update_status(status)

    def _build_ui(self):
        self.setFrameStyle(QFrame.Shape.StyledPanel)
        self.setStyleSheet("""
            QFrame {
                border: 1px solid #2a2a3e;
                border-radius: 6px;
                background: #12121f;
            }
        """)

        outer = QHBoxLayout(self)
        outer.setContentsMargins(12, 10, 12, 10)
        outer.setSpacing(12)

        self._dot = QLabel("●")
        self._dot.setFixedWidth(16)
        self._dot.setAlignment(Qt.AlignmentFlag.AlignCenter)
        outer.addWidget(self._dot)

        info = QVBoxLayout()
        info.setSpacing(3)

        title_row = QHBoxLayout()
        self._lbl_title = QLabel()
        self._lbl_title.setStyleSheet(
            "font-weight: bold; font-size: 13px; color: #e0e0ff; border: none;")
        title_row.addWidget(self._lbl_title)

        self._lbl_badge = QLabel()
        self._lbl_badge.setStyleSheet(
            "font-size: 10px; color: #44cc88; font-weight: bold; "
            "border: 1px solid #44cc88; border-radius: 3px; padding: 1px 5px;")
        self._lbl_badge.setVisible(False)
        title_row.addWidget(self._lbl_badge)
        title_row.addStretch()
        info.addLayout(title_row)

        self._lbl_desc = QLabel()
        self._lbl_desc.setStyleSheet("font-size: 11px; color: #888; border: none;")
        self._lbl_desc.setWordWrap(True)
        info.addWidget(self._lbl_desc)

        self._lbl_warning = QLabel()
        self._lbl_warning.setStyleSheet(
            "font-size: 11px; color: #ddaa44; border: none;")
        self._lbl_warning.setWordWrap(True)
        self._lbl_warning.setVisible(False)
        info.addWidget(self._lbl_warning)

        self._lbl_stats = QLabel()
        self._lbl_stats.setStyleSheet(
            "font-size: 11px; color: #6688aa; border: none;")
        info.addWidget(self._lbl_stats)

        outer.addLayout(info, stretch=1)

        self._progress = QProgressBar()
        self._progress.setFixedWidth(200)
        self._progress.setVisible(False)
        self._progress.setTextVisible(True)
        self._progress.setStyleSheet("""
            QProgressBar {
                border: 1px solid #333; border-radius: 3px;
                background: #0a0a18; color: #aaa;
                text-align: center; font-size: 9px;
            }
            QProgressBar::chunk { background: #4466cc; border-radius: 2px; }
        """)
        outer.addWidget(self._progress)

        self._lbl_file_count = QLabel()
        self._lbl_file_count.setStyleSheet(
            "font-size: 10px; color: #6688aa; border: none;")
        self._lbl_file_count.setVisible(False)
        outer.addWidget(self._lbl_file_count)

        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(6)

        self._btn_install = QPushButton(self.tr("Install"))
        self._btn_install.setFixedWidth(80)
        self._btn_install.clicked.connect(
            lambda: self.install_requested.emit(self._key))
        self._btn_install.setStyleSheet(self._btn_style("#224488", "#3366cc"))

        self._btn_browse = QPushButton(self.tr("Browse…"))
        self._btn_browse.setFixedWidth(80)
        self._btn_browse.clicked.connect(
            lambda: self.browse_requested.emit(self._key))
        self._btn_browse.setStyleSheet(self._btn_style("#223322", "#336633"))

        self._btn_cancel = QPushButton(self.tr("Cancel"))
        self._btn_cancel.setFixedWidth(80)
        self._btn_cancel.setVisible(False)
        self._btn_cancel.setStyleSheet(self._btn_style("#443322", "#885533"))

        self._btn_remove = QPushButton(self.tr("Remove"))
        self._btn_remove.setFixedWidth(80)
        self._btn_remove.clicked.connect(
            lambda: self.remove_requested.emit(self._key))
        self._btn_remove.setStyleSheet(self._btn_style("#442222", "#883333"))

        # One width for the four, so they line up from row to row: the widest
        # label any of them can show (the first is Install, Resume or Update),
        # in the stylesheet's 11 px font plus its padding and border; never
        # below the old 80 px. Translations ran past a fixed 80 px.
        f = QFont(self.font())
        f.setPixelSize(11)
        fm = QFontMetrics(f)
        w = max([80] + [fm.horizontalAdvance(t) + 22 for t in (
            self.tr("Install"), self.tr("Resume"), self.tr("Update"),
            self.tr("Browse…"), self.tr("Cancel"), self.tr("Remove"))])
        for b in (self._btn_install, self._btn_browse, self._btn_cancel, self._btn_remove):
            b.setFixedWidth(w)

        btn_layout.addWidget(self._btn_install)
        btn_layout.addWidget(self._btn_browse)
        btn_layout.addWidget(self._btn_cancel)
        btn_layout.addWidget(self._btn_remove)
        outer.addLayout(btn_layout)

    @staticmethod
    def _btn_style(bg, hover):
        return (f"QPushButton {{ background:{bg}; color:#ddd; border:1px solid #444; "
                f"border-radius:4px; padding:4px 8px; font-size:11px; }}"
                f"QPushButton:hover {{ background:{hover}; }}"
                f"QPushButton:disabled {{ color:#555; background:#1a1a2e; }}")

    def update_status(self, status: GroupStatus):
        g = status.group
        unit = _tr(getattr(g, "unit_label", "spectra"))

        self._lbl_title.setText(_tr(g.label))
        self._lbl_desc.setText(_tr(g.description))

        if g.recommended:
            self._lbl_badge.setText(self.tr("Recommended"))
            self._lbl_badge.setVisible(True)

        if g.warning:
            self._lbl_warning.setText(f"⚠  {_group_warning_text(g)}")
            self._lbl_warning.setVisible(True)

        # what the tier is for and how big it is, on the buttons that act on it
        if g.key == "astro_neighborhood":
            use = self.tr("3D star positions for the Neighborhood Explorer tab")
        elif g.key.startswith("astro_"):
            use = self.tr("Gaia star positions for plate solving, the Blind Solve Index and star identification")
        else:
            use = self.tr("Gaia XP spectra for color calibration (SFCC, SSSC), synthetic photometry "
                          "and Continuum Subtraction")
        self._btn_install.setToolTip(self.tr(
            "Download this tier: {0}. Size: {1}. Files already here are skipped, so this also resumes "
            "a stopped download.").format(use, " ".join(_group_size_text(g).split())))
        self._btn_browse.setToolTip(self.tr(
            "Use tier files you already have: pick one .sqlite file and SASpro copies it into the library "
            "folder, and offers to copy the tier's other files found beside it."))
        self._btn_remove.setToolTip(self.tr(
            "Delete this tier's files from the library folder, freeing {0:.1f} GB. You are asked to "
            "confirm first.").format(status.total_mb / 1024))
        self._btn_cancel.setToolTip(self.tr(
            "Stop the download. Files that finished stay installed; the one in progress is discarded "
            "and starts over the next time you click Install or Resume."))

        if status.needs_update and status.fully_installed:
            # Every file here, some from an older Gaia release.
            old = ", ".join(sorted(set(status.outdated_releases))) or "?"
            self._dot.setStyleSheet("color: #ddaa44; font-size: 14px;")
            if status.total_mb < 1024:     # "47 MB on disk", not "0.0 GB"
                self._lbl_stats.setText(self.tr(
                    "Gaia {0} installed  ·  {1:.0f} MB on disk  —  click Update for Gaia {2}: {3}"
                ).format(old, status.total_mb, g.release, _group_size_text(g)))
            else:
                self._lbl_stats.setText(self.tr(
                    "Gaia {0} installed  ·  {1:.1f} GB on disk  —  click Update for Gaia {2}: {3}"
                ).format(old, status.total_mb / 1024, g.release, _group_size_text(g)))
            self._btn_install.setText(self.tr("Update"))
            self._btn_install.setToolTip(self.tr(
                "Download the Gaia {0} version of this tier: {1}. Each file replaces its {2} "
                "version as it finishes, so the tier keeps working meanwhile.").format(
                g.release, " ".join(_group_size_text(g).split()), old))
            self._btn_install.setVisible(True)
            self._btn_browse.setVisible(False)
            self._btn_remove.setVisible(True)

        elif status.fully_installed:
            self._dot.setStyleSheet("color: #44cc66; font-size: 14px;")
            # Prefer the exact build-time count when we have it; only fall back
            # to a live COUNT(*) result (spectral tab) when we don't.
            n = g.n_items if g.n_items is not None else status.total_spectra
            n_str = f"{n:,} {unit}" if n else f"— {unit}"
            if status.total_mb < 1024:
                self._lbl_stats.setText(
                    self.tr("{0}  ·  {1:.0f} MB on disk  ·  {2}/{3} files").format(n_str, status.total_mb, len(status.installed), len(g.filenames))
                )
            else:
                self._lbl_stats.setText(
                    self.tr("{0}  ·  {1:.1f} GB on disk  ·  {2}/{3} files").format(n_str, status.total_mb / 1024, len(status.installed), len(g.filenames))
                )
            self._btn_install.setVisible(False)
            self._btn_browse.setVisible(False)
            self._btn_remove.setVisible(True)

        elif status.partially_installed:
            # (Older-release files here too are replaced by the same Resume.)
            self._dot.setStyleSheet("color: #ddaa44; font-size: 14px;")
            # Partial: a build-time total would be misleading (not all files are
            # here), so report files + disk only.
            counted = (f"{status.total_spectra:,} {unit}  ·  "
                       if status.total_spectra else "")
            if status.total_mb < 1024:
                self._lbl_stats.setText(
                    self.tr("Partial: {0}/{1} files  ·  {2}{3:.0f} MB on disk  —  click Install to resume").format(len(status.installed), len(g.filenames), counted, status.total_mb)
                )
            else:
                self._lbl_stats.setText(
                    self.tr("Partial: {0}/{1} files  ·  {2}{3:.1f} GB on disk  —  click Install to resume").format(len(status.installed), len(g.filenames), counted, status.total_mb / 1024)
                )
            self._btn_install.setText(self.tr("Resume"))
            self._btn_install.setVisible(True)
            self._btn_browse.setVisible(True)
            self._btn_remove.setVisible(True)

        else:
            self._dot.setStyleSheet("color: #555; font-size: 14px;")
            self._lbl_stats.setText(
                self.tr("Not installed  ·  {0}  ·  {1}").format(_group_count_text(g), _group_size_text(g))
            )
            self._btn_install.setText(self.tr("Install"))
            self._btn_install.setVisible(True)
            self._btn_browse.setVisible(True)
            self._btn_remove.setVisible(False)

    def set_downloading(self, downloading: bool, cancel_cb=None):
        self._btn_install.setEnabled(not downloading)
        self._btn_browse.setEnabled(not downloading)
        self._btn_remove.setEnabled(not downloading)
        self._progress.setVisible(downloading)
        self._lbl_file_count.setVisible(downloading)
        self._btn_cancel.setVisible(downloading)
        if cancel_cb:
            try:
                self._btn_cancel.clicked.disconnect()
            except Exception:
                pass
            self._btn_cancel.clicked.connect(cancel_cb)
        if not downloading:
            self._progress.setValue(0)
            self._lbl_file_count.setText("")

    def update_file_progress(self, done_mb: float, total_mb: float, msg: str):
        try:
            from PyQt6 import sip
            if sip.isdeleted(self) or sip.isdeleted(self._progress):
                return
        except Exception:
            return
        self._progress.setVisible(True)
        if total_mb > 0:
            total_kb = int(total_mb * 1024)
            done_kb  = int(done_mb  * 1024)
            self._progress.setMaximum(total_kb)
            self._progress.setValue(done_kb)
            self._progress.setFormat(f"{done_mb:.0f}/{total_mb:.0f} MB  ({int(done_mb/total_mb*100)}%)")
        else:
            self._progress.setMaximum(0)
            self._progress.setValue(0)
            self._progress.setFormat("")
            self._lbl_file_count.setVisible(True)
            self._lbl_file_count.setText(f"{done_mb:,.0f} MB")

    def update_group_progress(self, done: int, total: int):
        try:
            from PyQt6 import sip
            if sip.isdeleted(self) or sip.isdeleted(self._progress):
                return
        except Exception:
            return
        if self._progress.maximum() > 0:
            self._lbl_file_count.setText(self.tr("{0}/{1} files").format(done, total))
        else:
            current = self._lbl_file_count.text()
            mb_part = current.split("·")[0].strip() if "·" in current else current
            self._lbl_file_count.setText(f"{mb_part}  ·  " + self.tr("{0}/{1} files").format(done, total))


# ══════════════════════════════════════════════════════════════════════════════
#  True star colour from XP spectra
# ══════════════════════════════════════════════════════════════════════════════
#
# The XP library's `synth_phot` table is empty (never populated by the bulk
# builder) and DR3 files leave `sources.bp_rp` NULL (DR4 files carry it, unused
# here so far), so there is no shortcut: to get
# a real colour we integrate the actual 343-point spectrum against the CIE 1931
# colour matching functions. That costs a zlib.decompress + a few dot products
# per star, which is fine for thousands and hopeless for millions — hence the
# star cap and the worker thread.

# np.trapz was REMOVED in NumPy 2.0. SASpro pins numpy = "*", so bind whichever
# name exists rather than assuming.
_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")


def _cie_cmf(wl: np.ndarray):
    """
    CIE 1931 2° colour matching functions via Wyman, Sloan & Shirley (2013),
    JCGT — multi-lobe piecewise-Gaussian fits. ~1% accurate, no lookup table.
    """
    def g(x, mu, s1, s2):
        s = np.where(x < mu, s1, s2)
        return np.exp(-0.5 * ((x - mu) / s) ** 2)

    xb = (1.056 * g(wl, 599.8, 37.9, 31.0)
          + 0.362 * g(wl, 442.0, 16.0, 26.7)
          - 0.065 * g(wl, 501.1, 20.4, 26.2))
    yb = (0.821 * g(wl, 568.8, 46.9, 40.5)
          + 0.286 * g(wl, 530.9, 16.3, 31.1))
    zb = (1.217 * g(wl, 437.0, 11.8, 36.0)
          + 0.681 * g(wl, 459.0, 26.0, 13.8))
    return xb, yb, zb


_CMF_X, _CMF_Y, _CMF_Z = _cie_cmf(WL_GRID.astype(np.float64))

# The Sun's north rotational pole (IAU: RA 286.13°, Dec +63.87°, ICRS),
# expressed as a unit vector in the same galactic frame the explorer plots in.
# Verified: the angle between this and the ecliptic pole comes out to 7.25°,
# the Sun's known obliquity — which cross-checks both the pole coordinates and
# the ICRS->galactic rotation.
#
# Note this is a *tilt*, not a direction of motion. It says how the solar
# system is oriented relative to the galactic disk. Nothing travels along it.
SOLAR_NORTH_POLE_GAL = np.array([-0.0716, +0.9193, +0.3870], dtype=np.float32)

# XYZ -> linear sRGB (D65)
_XYZ_TO_RGB = np.array([[ 3.2406, -1.5372, -0.4986],
                        [-0.9689,  1.8758,  0.0415],
                        [ 0.0557, -0.2040,  1.0570]])


def spectrum_to_srgb(flux: np.ndarray) -> np.ndarray:
    """
    One XP spectrum (343 samples, 336–1020 nm) -> sRGB in 0..1.

    Luminance is normalised away: we keep only chromaticity, because apparent
    brightness is already encoded in the point size. Without this, every star
    would render as some shade of "very dim" and the colour would be invisible.

    Verified against blackbodies: 2500 K -> deep orange, 5772 K -> near-white,
    10000 K -> blue, with B/R strictly increasing in temperature.
    """
    X = _trapz(flux * _CMF_X, WL_GRID)
    Y = _trapz(flux * _CMF_Y, WL_GRID)
    Z = _trapz(flux * _CMF_Z, WL_GRID)
    if not np.isfinite(Y) or Y <= 0:
        return np.array([1.0, 1.0, 1.0], dtype=np.float32)

    xyz = np.array([X, Y, Z], dtype=np.float64) / Y
    lin = _XYZ_TO_RGB @ xyz
    lin = np.clip(lin, 0.0, None)          # clip out-of-gamut negatives
    peak = lin.max()
    if peak > 0:
        lin = lin / peak

    srgb = np.where(lin <= 0.0031308,
                    12.92 * lin,
                    1.055 * np.power(lin, 1.0 / 2.4) - 0.055)
    return np.clip(srgb, 0.0, 1.0).astype(np.float32)

# The live download cache (gaia_xp_cache.sqlite) is filled by GaiaDownloader,
# which queries gaiadr3 tables, so its source_ids are DR3 ids.
from setiastro.saspro.gaia_release import LIVE_ARCHIVE_RELEASE as LIVE_CACHE_RELEASE


def get_spectrum_any(source_id: int,
                     release: Optional[str] = None) -> Optional[CalibratedSpectrum]:
    """
    Primary-key lookup for one XP spectrum, for display: installed bulk library
    first, then the bright stars bundled with SASpro (G < 4, DR4), then the live
    download cache. Returns None if none has it (the common case — the XP
    library covers G ≈ 4–17 in DR4, 2.2–15 in DR3).

    `release` says which Gaia release the source_id belongs to. Pass it when
    the id came from another library file (the neighborhood extract): only
    files of that release are searched, and the DR3-only live cache is skipped
    for any other release. None keeps the old search-everything behaviour.
    """
    sid = int(source_id)

    try:
        spec = get_library().get_spectrum(sid, release=release)
        if spec is not None:
            return spec
    except Exception:
        pass

    try:
        spec = get_bright_xp().get_spectrum(sid, release=release)
        if spec is not None:
            return spec
    except Exception:
        pass

    if release is not None and release != LIVE_CACHE_RELEASE:
        return None

    try:
        from setiastro.saspro.gaia_downloader import GaiaSpectraDB
        base = QStandardPaths.writableLocation(
            QStandardPaths.StandardLocation.AppDataLocation)
        db_path = os.path.join(base, "gaia", "gaia_xp_cache.sqlite")
        if os.path.exists(db_path):
            db = GaiaSpectraDB(db_path)
            # The bulk library was already searched above (pinned when a
            # release was given); read the cache table alone, or its own
            # unpinned bulk pass would undo the pin.
            cached = db.get_spectrum(sid, check_bulk=False)
            db.close()
            if cached is not None:
                return CalibratedSpectrum(
                    source_id=sid,
                    wavelengths=cached.wavelengths,
                    flux=cached.flux,
                    flux_error=cached.flux_error,
                )
    except Exception:
        pass

    return None


_bright_colours: Dict[str, Dict[int, np.ndarray]] = {}


def _bundled_bright_colours(release: Optional[str]) -> Dict[int, np.ndarray]:
    """{source_id: sRGB} for the bundled G < 4 stars (BRIGHT_XP_FILE), when the
    caller's ids are from the same Gaia release: an id can name another star in
    another release. 632 stars, integrated once per session."""
    try:
        bright = get_bright_xp()
        rel = bright.release()
    except Exception:
        return {}
    if rel is None or release != rel:
        return {}
    if rel not in _bright_colours:
        out: Dict[int, np.ndarray] = {}
        try:
            for sid, flux in bright.get_spectra(bright.source_ids(), release=rel).items():
                out[int(sid)] = np.asarray(
                    spectrum_to_srgb(np.asarray(flux, dtype=np.float64)), dtype=np.float32)
        except Exception as e:
            print(f"[BundledBrightXP] colours failed: {e}")
        _bright_colours[rel] = out
    return _bright_colours[rel]


class _SpectrumColourWorker(QThread):
    """
    Resolves true colours for a set of Gaia source_ids off the UI thread.

    get_spectrum(sid) is a primary-key hit, but it may probe each installed XP
    file in turn, and every hit costs a zlib.decompress. So we cap the work and
    spend it on the brightest stars, where colour is most visible anyway.
    """
    finished_colours = _Signal(object, object)   # rgb (N,3) float32, found mask (N,) bool
    failed           = _Signal(str)

    def __init__(self, source_ids: np.ndarray, order: np.ndarray,
                 release: Optional[str] = None, parent=None):
        super().__init__(parent)
        self._sids  = source_ids
        self._order = order          # indices to attempt, brightest first
        # Release the source_ids belong to; only XP files of that release are
        # searched, since an id can name a different star in another release.
        self._release = release
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            lib = get_library()
            if not lib.installed_bands():
                self.failed.emit(self.tr("No XP spectral tiers installed."))
                return

            n = len(self._sids)
            rgb   = np.zeros((n, 3), dtype=np.float32)
            found = np.zeros(n, dtype=bool)

            for i in self._order:
                if self._cancel:
                    return
                sid = int(self._sids[i])
                try:
                    spec = lib.get_spectrum(sid, release=self._release)
                except Exception:
                    spec = None
                if spec is None:
                    continue
                rgb[i]   = spectrum_to_srgb(spec.flux.astype(np.float64))
                found[i] = True

            self.finished_colours.emit(rgb, found)
        except Exception as e:
            self.failed.emit(str(e))


# ══════════════════════════════════════════════════════════════════════════════
#  Stellar Neighborhood Explorer  (3D)
# ══════════════════════════════════════════════════════════════════════════════

def _star_colors(gmag: np.ndarray, dist_pc: np.ndarray, mode: str) -> np.ndarray:
    """
    Map a per-star scalar to RGBA. No matplotlib dependency — a hand-rolled
    blue-white-orange ramp that reads roughly like stellar luminosity.

    mode:
      "absmag"  — absolute G, M_G = G - 5*log10(d) + 5. A luminosity proxy:
                  low (bright/luminous) -> blue-white, high (dim dwarfs) -> orange.
                  NOTE: without BP-RP this is NOT temperature. A luminous red
                  giant and a hot blue dwarf can share an absolute magnitude.
      "appmag"  — apparent G, i.e. how bright it looks from here.
      "dist"    — distance from the Sun.
    """
    n = gmag.shape[0]
    if n == 0:
        return np.empty((0, 4), dtype=np.float32)

    if mode == "dist":
        v = dist_pc.astype(np.float64)
    elif mode == "appmag":
        v = gmag.astype(np.float64)
    else:  # absmag
        with np.errstate(divide="ignore", invalid="ignore"):
            d = np.maximum(dist_pc.astype(np.float64), 1e-6)
            v = gmag.astype(np.float64) - 5.0 * np.log10(d) + 5.0

    finite = np.isfinite(v)
    if not finite.any():
        out = np.tile(np.array([1, 1, 1, 0.9], dtype=np.float32), (n, 1))
        return out

    # Robust normalization: 5th-95th percentile so a couple of outliers don't
    # flatten the whole ramp.
    lo, hi = np.percentile(v[finite], [5, 95])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = np.nanmin(v[finite]), np.nanmax(v[finite])
        if hi <= lo:
            hi = lo + 1.0
    t = np.clip((v - lo) / (hi - lo), 0.0, 1.0)
    t[~finite] = 0.5   # unknown magnitude -> mid ramp

    # ramp: 0 -> blue-white (luminous), 0.5 -> white/cream, 1 -> orange-red (dim)
    c0 = np.array([0.68, 0.80, 1.00])
    c1 = np.array([1.00, 0.99, 0.92])
    c2 = np.array([1.00, 0.52, 0.28])
    tt = t[:, None]
    lower = c0 + (c1 - c0) * (tt / 0.5)
    upper = c1 + (c2 - c1) * ((tt - 0.5) / 0.5)
    rgb = np.where(tt < 0.5, lower, upper)

    rgba = np.empty((n, 4), dtype=np.float32)
    rgba[:, :3] = rgb
    rgba[:, 3] = 0.85
    return rgba


def _star_sizes(gmag: np.ndarray, base: float = 4.0) -> np.ndarray:
    """Apparent brightness -> point size in pixels. Brighter stars render bigger."""
    n = gmag.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float32)
    g = gmag.astype(np.float64)
    finite = np.isfinite(g)
    if not finite.any():
        return np.full(n, base, dtype=np.float32)
    lo, hi = np.percentile(g[finite], [2, 98])
    if hi <= lo:
        hi = lo + 1.0
    t = np.clip((g - lo) / (hi - lo), 0.0, 1.0)   # 0 = bright, 1 = faint
    t[~finite] = 0.8
    sizes = base * (2.6 - 2.1 * t)                # bright ~2.6x base, faint ~0.5x
    return np.maximum(sizes, 1.2).astype(np.float32)


_bright_cache: Optional[Dict[str, np.ndarray]] = None
_BRIGHT_LOAD_ERROR = ""


def load_bright_stars() -> Optional[Dict[str, np.ndarray]]:
    """
    The hardcoded bright stars Gaia can't see (it saturates below G≈3), built by
    build_bright_stars_3d.py. Returns arrays shaped like a neighborhood load, or
    None if the module isn't present.

    Their `source_id` is NEGATIVE — a sentinel meaning "not a Gaia source". The
    explorer keys off `is_bright` rather than the sign, but a negative id makes
    an accidental Gaia lookup fail loudly instead of silently hitting the wrong
    star.
    """
    global _bright_cache, _BRIGHT_LOAD_ERROR
    if _bright_cache is not None:
        return _bright_cache
    try:
        from setiastro.saspro.bright_stars_3d import BRIGHT_STARS_3D
    except Exception as e:
        _BRIGHT_LOAD_ERROR = str(e)
        return None

    n = len(BRIGHT_STARS_3D)
    if n == 0:
        return None

    d = {
        "source_id": np.arange(-1, -(n + 1), -1, dtype=np.int64),
        "xyz":       np.empty((n, 3), dtype=np.float32),
        "dist_pc":   np.empty(n, dtype=np.float32),
        "gmag":      np.empty(n, dtype=np.float32),   # V mag; used for sizing
        "ruwe":      np.full(n, np.nan, dtype=np.float32),
        "ra":        np.empty(n, dtype=np.float64),
        "dec":       np.empty(n, dtype=np.float64),
        "rgb":       np.empty((n, 3), dtype=np.float32),
        "is_bright": np.ones(n, dtype=bool),
        "name":      np.empty(n, dtype=object),
        "simbad_id": np.empty(n, dtype=object),
        "sp_type":   np.empty(n, dtype=object),
        "teff":      np.empty(n, dtype=np.float32),
        "plx_ok":    np.empty(n, dtype=bool),
    }
    for i, row in enumerate(BRIGHT_STARS_3D):
        (name, sid, ra, dec, vmag, dist, plx, plx_err, plx_ok,
         x, y, z, r, g, b, teff, sp) = row
        d["xyz"][i]     = (x, y, z)
        d["dist_pc"][i] = dist
        d["gmag"][i]    = vmag
        d["ra"][i]      = ra
        d["dec"][i]     = dec
        d["rgb"][i]     = (r, g, b)
        d["name"][i]      = name
        d["simbad_id"][i] = sid
        d["sp_type"][i]   = sp
        d["teff"][i]      = teff
        d["plx_ok"][i]    = bool(plx_ok)

    _bright_cache = d
    return d


def _merge_bright(gaia: Dict[str, np.ndarray], extent_pc: float,
                  shape: str = "sphere",
                  min_pc: Optional[float] = None,
                  wedge: Optional[tuple] = None) -> Dict[str, np.ndarray]:
    """
    Append the hardcoded bright stars (within max_pc) to a neighborhood load.

    Most of these stars are absent from gaia_source (Gaia saturates on them),
    but Gaia DR4 does measure about 30 of them (V 1.8-2.6: Alkaid, Polaris,
    Mizar, Arneb ...), and its tiers reach 1 kpc. Those Gaia rows are dropped
    so each star shows once, under its name (positional match below).
    """
    bright = load_bright_stars()
    n_g = len(gaia["source_id"])

    # Give the Gaia rows the extra columns the bright stars carry.
    out = dict(gaia)
    out["is_bright"] = np.zeros(n_g, dtype=bool)
    out["rgb"]       = np.full((n_g, 3), np.nan, dtype=np.float32)
    out["name"]      = np.full(n_g, None, dtype=object)
    out["simbad_id"] = np.full(n_g, None, dtype=object)
    out["sp_type"]   = np.full(n_g, None, dtype=object)
    out["teff"]      = np.zeros(n_g, dtype=np.float32)
    out["plx_ok"]    = np.ones(n_g, dtype=bool)

    if bright is None:
        return out

    if shape == "cube":
        b = bright["xyz"]
        keep = ((np.abs(b[:, 0]) <= extent_pc)
                & (np.abs(b[:, 1]) <= extent_pc)
                & (np.abs(b[:, 2]) <= extent_pc))
    else:
        keep = bright["dist_pc"] <= extent_pc
    if min_pc is not None and min_pc > 0.0:
        keep &= bright["dist_pc"] >= min_pc
    if wedge is not None:
        l0, b0, half_l, half_b = wedge
        bx = bright["xyz"]
        x, y, z = bx[:, 0], bx[:, 1], bx[:, 2]
        rr = np.sqrt(x * x + y * y + z * z)
        rr = np.where(rr > 0, rr, 1.0)
        b_star = np.degrees(np.arcsin(np.clip(z / rr, -1.0, 1.0)))
        l_star = np.degrees(np.arctan2(y, x))
        dlon = (l_star - l0 + 180.0) % 360.0 - 180.0
        wk = np.abs(b_star - b0) <= half_b
        if half_l < 90.0:
            wk &= np.abs(dlon) <= half_l
        keep &= wk
    if not keep.any():
        return out

    # The Gaia copy of a listed star: within 30" (proper motion between the
    # list's J2000 positions and Gaia's epoch) and 1 mag (G against V; red
    # stars differ most). Mizar B, 16" from Mizar and 1.7 mag fainter, stays.
    if n_g:
        g_mag = np.asarray(gaia["gmag"], dtype=np.float64)
        b_mag = bright["gmag"][keep].astype(np.float64)
        cand = np.flatnonzero(g_mag < b_mag.max() + 1.0)
        if cand.size:
            gra = np.radians(np.asarray(gaia["ra"], dtype=np.float64)[cand])
            gde = np.radians(np.asarray(gaia["dec"], dtype=np.float64)[cand])
            bra = np.radians(bright["ra"][keep])[:, None]
            bde = np.radians(bright["dec"][keep])[:, None]
            cos_sep = (np.sin(bde) * np.sin(gde)
                       + np.cos(bde) * np.cos(gde) * np.cos(bra - gra))
            same = ((cos_sep > math.cos(math.radians(30.0 / 3600.0)))
                    & (np.abs(b_mag[:, None] - g_mag[cand]) < 1.0))
            dup = cand[same.any(axis=0)]
            if dup.size:
                stay = np.ones(n_g, dtype=bool)
                stay[dup] = False
                for k in out:
                    out[k] = out[k][stay]

    for k in out:
        if k == "xyz":
            out[k] = np.vstack([out[k], bright[k][keep]])
        else:
            out[k] = np.concatenate([out[k], bright[k][keep]])

    # Nearest first, so Alpha Cen / Sirius head the table as they should.
    order = np.argsort(out["dist_pc"], kind="stable")
    for k in out:
        out[k] = out[k][order]
    return out


# ══════════════════════════════════════════════════════════════════════════════
#  Asterisms — familiar constellations in true 3D
# ══════════════════════════════════════════════════════════════════════════════
#
# These stars are naked-eye bright (G ≲ 3), which is exactly why Gaia doesn't
# have them — so there's no database to query and hardcoding is both the fast
# path and the only accurate one. Each entry lists its stars as
# (name, ra_deg, dec_deg, dist_pc); XYZ is derived at load time via astropy into
# the same galactic frame the explorer plots in. `lines` are index pairs into
# `stars` (0-based, in listed order) drawn as connectors.
#
# RA/Dec are precise (sky positions don't move). DISTANCES are the honest weak
# point: Hipparcos/Gaia parallaxes for the nearby ones, but the distant OB stars
# — Orion's belt especially — are poorly constrained (published values disagree
# by 2x). Values flagged "approx" are good enough for the visual and easy to
# tune. The whole point of the demo is the depth *spread*, not 3-sig-fig ranges.

ASTERISMS: Dict[str, dict] = {
    "Orion": {
        "stars": [
            ("Betelgeuse", 88.7929,  7.4071, 168.0),  # α — approx; 150–220 pc, contested
            ("Bellatrix",  81.2828,  6.3497,  77.0),  # γ
            ("Alnitak",    85.1897, -1.9426, 250.0),  # ζ belt — approx
            ("Alnilam",    84.0534, -1.2019, 600.0),  # ε belt — approx, the far one
            ("Mintaka",    83.0016, -0.2991, 380.0),  # δ belt — approx
            ("Saiph",      86.9391, -9.6696, 198.0),  # κ
            ("Rigel",      78.6345, -8.2017, 265.0),  # β
            ("Meissa",     83.7845,  9.9341, 330.0),  # λ head — approx
        ],
        "lines": [(0, 1), (0, 2), (1, 4), (2, 3), (3, 4),
                  (2, 5), (4, 6), (7, 0), (7, 1)],
    },
    "Big Dipper": {
        "stars": [
            ("Dubhe",  165.9319, 61.7511, 37.7),  # α — breaks the group (123 ly)
            ("Merak",  165.4603, 56.3825, 24.5),  # β
            ("Phecda", 178.4577, 53.6948, 25.5),  # γ
            ("Megrez", 183.8565, 57.0326, 24.7),  # δ
            ("Alioth", 193.5073, 55.9598, 25.3),  # ε
            ("Mizar",  200.9814, 54.9254, 25.6),  # ζ
            ("Alkaid", 206.8852, 49.3133, 31.9),  # η — breaks the group (104 ly)
        ],
        "lines": [(0, 1), (1, 2), (2, 3), (3, 0),   # bowl
                  (3, 4), (4, 5), (5, 6)],          # handle
    },
    "Leo": {
        "stars": [
            ("Regulus",  152.0929, 11.9672,  24.0),  # α
            ("Eta Leo",  151.8333, 16.7627, 550.0),  # η — distant supergiant, approx
            ("Algieba",  154.9926, 19.8415,  40.0),  # γ
            ("Adhafera", 154.1725, 23.4173,  84.0),  # ζ
            ("Rasalas",  148.1913, 26.0068,  38.0),  # μ
            ("Ras Elased", 146.4626, 23.7740, 75.0),  # ε
            ("Zosma",    168.5271, 20.5237,  18.0),  # δ
            ("Chort",    168.5600, 15.4297,  50.0),  # θ
            ("Denebola", 177.2649, 14.5720,  11.0),  # β — the near tail
        ],
        "lines": [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5),   # the Sickle
                  (2, 6), (6, 7), (7, 0), (6, 8), (7, 8)],   # body + tail
    },
    "Scorpius": {
        "stars": [
            ("Acrab",    241.3593, -19.8055, 120.0),  # β head
            ("Dschubba", 240.0834, -22.6217, 150.0),  # δ head
            ("Pi Sco",   239.7130, -26.1141, 180.0),  # π head
            ("Antares",  247.3519, -26.4320, 170.0),  # α heart
            ("Tau Sco",  248.9705, -28.2160, 150.0),  # τ
            ("Eps Sco",  252.5410, -34.2935,  20.0),  # ε — foreground surprise
            ("Mu Sco",   253.0839, -38.0175, 155.0),  # μ — approx
            ("Zeta Sco", 253.4986, -42.3612, 150.0),  # ζ — approx (bright pair)
            ("Eta Sco",  258.0377, -43.2392,  22.0),  # η — foreground surprise
            ("Sargas",   264.3297, -42.9978,  90.0),  # θ
            ("Kappa Sco",265.6220, -39.0300, 145.0),  # κ — approx
            ("Lesath",   262.6910, -37.2958, 175.0),  # υ — approx
            ("Shaula",   263.4022, -37.1038, 180.0),  # λ stinger
        ],
        "lines": [(0, 1), (1, 2), (1, 3),                       # head fan → heart
                  (3, 4), (4, 5), (5, 6), (6, 7), (7, 8),        # tail curve
                  (8, 9), (9, 10), (10, 12), (12, 11)],          # to the stinger
    },
    "Cygnus": {
        # The Northern Cross. Gienah (ε) is a 22 pc foreground star while Sadr
        # sits ~560 pc back — the cross is a nearby wingtip on a distant body.
        "stars": [
            ("Deneb",   310.3580, 45.2803, 433.0),  # α — approx; 430–800 pc, contested
            ("Sadr",    305.5571, 40.2567, 560.0),  # γ chest — approx (~1800 ly)
            ("Gienah",  311.5528, 33.9696,  22.3),  # ε wing — near foreground
            ("Fawaris", 296.2443, 45.1310,  50.0),  # δ wing — approx
            ("Albireo", 292.6804, 27.9597, 120.0),  # β beak — approx (Gaia ~100–120 pc)
        ],
        "lines": [(0, 1), (1, 4), (2, 1), (3, 1)],  # tail–chest–beak + the crossbeam
    },
    "Boötes": {
        # The Kite. Arcturus and Muphrid are both ~11 pc — the bottom apex is
        # right on top of you while the rest of the kite floats at 26–68 pc.
        "stars": [
            ("Arcturus", 213.9153, 19.1824, 11.26),  # α
            ("Muphrid",  208.6714, 18.3977, 11.41),  # η — near, like Arcturus
            ("Izar",     221.2467, 27.0742, 63.0),   # ε — approx
            ("Delta Boo",224.6390, 33.3151, 37.0),   # δ — approx
            ("Nekkar",   225.4867, 40.3903, 68.0),   # β — approx
            ("Seginus",  218.0196, 38.3082, 26.0),   # γ — approx
            ("Rho Boo",  218.0186, 30.3714, 45.0),   # ρ — approx
        ],
        "lines": [(0, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 0),  # the kite
                  (0, 1)],                                          # foot to Muphrid
    },
    "Taurus": {
        # The face is the Hyades V at ~47 pc, but Aldebaran (20 pc) is a line-of-
        # sight impostor floating in front of it, and the ζ horn runs back to
        # ~130 pc. Distances beyond Aldebaran are approximate.
        "stars": [
            ("Aldebaran", 68.9802, 16.5093,  20.4),  # α — foreground, NOT a Hyad
            ("Ain",       67.1543, 19.1804,  45.0),  # ε — Hyades
            ("Delta Tau", 65.7338, 17.5426,  47.0),  # δ¹ — Hyades
            ("Gamma Tau", 64.4735, 15.6276,  47.0),  # γ — nose of the V
            ("Theta Tau", 67.1683, 15.8712,  47.0),  # θ — Hyades
            ("Elnath",    81.5730, 28.6075,  40.0),  # β — north horn tip
            ("Zeta Tau",  84.4111, 21.1425, 130.0),  # ζ — south horn tip, approx
        ],
        "lines": [(1, 2), (2, 3), (0, 4), (4, 3),   # the V (both branches → nose)
                  (1, 5), (0, 6)],                   # the two horns
    },
    "Cassiopeia": {
        # The W. Caph (β) is ~17 pc while Gamma sits ~168 pc back, so the zigzag
        # skews hard in depth. Distances beyond the near stars are approximate.
        "stars": [
            ("Segin",   28.5988, 63.6701, 130.0),  # ε — approx (~440 ly)
            ("Ruchbah", 21.4538, 60.2353,  30.5),  # δ
            ("Gamma Cas",14.1772, 60.7167, 168.0), # γ — approx (~550 ly)
            ("Schedar", 10.1268, 56.5373,  70.0),  # α — approx (~228 ly)
            ("Caph",     2.2945, 59.1498,  16.7),  # β — near foreground
        ],
        "lines": [(0, 1), (1, 2), (2, 3), (3, 4)],  # the W zigzag
    },
    "Summer Triangle": {
        # Three "equal-looking" first-magnitude stars spanning almost 85× in
        # depth — the single hardest depth-shock in the set. Deneb's distance is
        # contested (430–800 pc); the near two are rock-solid Gaia/Hipparcos.
        "stars": [
            ("Vega",   279.2347, 38.7837,   7.68),  # α Lyr
            ("Altair", 297.6958,  8.8683,   5.13),  # α Aql
            ("Deneb",  310.3580, 45.2803, 433.0),   # α Cyg — approx, far vertex
        ],
        "lines": [(0, 1), (1, 2), (2, 0)],
    },
}
ASTERISM_ORDER = ["Orion", "Big Dipper", "Leo", "Scorpius",
                  "Cygnus", "Boötes", "Taurus",
                  "Cassiopeia", "Summer Triangle"]


class _NeighborhoodLoadWorker(QThread):
    """Runs the (potentially large) sphere query off the UI thread."""
    loaded = _Signal(object)
    failed = _Signal(str)

    def __init__(self, extent_pc: float, shape: str, max_ruwe: Optional[float],
                 max_gmag: Optional[float], limit: int,
                 min_pc: Optional[float] = None, wedge: Optional[tuple] = None,
                 parent=None):
        super().__init__(parent)
        self._extent   = extent_pc
        self._shape    = shape
        self._max_ruwe = max_ruwe
        self._max_gmag = max_gmag
        self._limit    = limit
        self._min      = min_pc
        self._wedge    = wedge

    def run(self):
        try:
            lib = get_neighborhood_library()
            data = lib.load_region(self._extent, self._shape, self._max_ruwe,
                                   self._max_gmag, self._limit,
                                   min_pc=self._min, wedge=self._wedge)
            if data is None:
                self.failed.emit(self.tr("Neighborhood library is not installed."))
                return
            # The source_ids belong to the extract's release; the tab pins
            # every later lookup by id (XP colours, spectra, SIMBAD) to it.
            # Not an array: _on_loaded pops it before anything iterates keys.
            data["gaia_release"] = lib.release()
            self.loaded.emit(data)
        except Exception as e:
            self.failed.emit(str(e))


def _build_pickable_gl_view(gl):

    class _PickableGLView(gl.GLViewWidget):
        """
        GLViewWidget that reports which scatter point was clicked.

        pyqtgraph has no built-in 3D picking, so we project every displayed
        point through the current MVP matrix and take the nearest hit within a
        pixel radius. Cheap enough at the point counts this tab renders, and it
        avoids a colour-picking render pass.

        Click vs. drag is distinguished by cursor travel: an orbit drag moves
        several pixels, a selection click does not.
        """
        pointPicked      = _Signal(int)          # index into the current point array
        pointRightClicked = _Signal(int, object)  # index, global QPoint

        def __init__(self, parent=None):
            super().__init__(parent)
            self._pick_pts: Optional[np.ndarray] = None    # (N,3) float32
            self._press_pos = None

        def set_pick_points(self, pts: Optional[np.ndarray]):
            self._pick_pts = pts

        def mousePressEvent(self, ev):
            self._press_pos = ev.position() if hasattr(ev, "position") else ev.localPos()
            super().mousePressEvent(ev)

        def mouseReleaseEvent(self, ev):
            # base class mouseReleaseEvent is a no-op; safe to not call through
            pos = ev.position() if hasattr(ev, "position") else ev.localPos()
            if self._press_pos is not None:
                dx = pos.x() - self._press_pos.x()
                dy = pos.y() - self._press_pos.y()
                if (dx * dx + dy * dy) <= 16.0:      # < 4 px travel => a click
                    idx = self._pick_index(pos)
                    if idx is not None:
                        btn = ev.button()
                        if btn == Qt.MouseButton.LeftButton:
                            self.pointPicked.emit(idx)
                        elif btn == Qt.MouseButton.RightButton:
                            if hasattr(ev, "globalPosition"):
                                gp = ev.globalPosition().toPoint()
                            else:
                                gp = ev.globalPos()
                            self.pointRightClicked.emit(idx, gp)
            self._press_pos = None

        def _mvp(self) -> Optional[np.ndarray]:
            """
            Model-view-projection matrix, across pyqtgraph versions.

            0.13.x:  projectionMatrix(region=None)      -- derives the viewport
            0.14.0:  projectionMatrix(region, viewport) -- both REQUIRED

            Calling the 0.13 form on 0.14 raises TypeError. That used to be
            swallowed by a bare except, so _pick_index returned None and every
            click silently did nothing. Try the new signature first, fall back
            to the old, and report anything else rather than hiding it.
            """
            try:
                viewport = self.getViewport()
            except Exception:
                viewport = (0, 0, self.width(), self.height())

            proj_q = None
            try:
                # pyqtgraph >= 0.14: region and viewport are required.
                proj_q = self.projectionMatrix(viewport, viewport)
            except TypeError:
                try:
                    proj_q = self.projectionMatrix()      # pyqtgraph <= 0.13
                except Exception as e:
                    print(f"[Neighborhood] projectionMatrix failed: {e}")
                    return None
            except Exception as e:
                print(f"[Neighborhood] projectionMatrix failed: {e}")
                return None

            try:
                view_q = self.viewMatrix()
                # QMatrix4x4.data() is COLUMN-major; reshape gives the transpose.
                proj = np.array(proj_q.data(), dtype=np.float64).reshape(4, 4).T
                view = np.array(view_q.data(), dtype=np.float64).reshape(4, 4).T
                return proj @ view
            except Exception as e:
                print(f"[Neighborhood] viewMatrix failed: {e}")
                return None

        def _pick_index(self, pos) -> Optional[int]:
            """Nearest displayed point to `pos`, or None if nothing within 12 px."""
            pts = self._pick_pts
            if pts is None or len(pts) == 0:
                return None
            mvp = self._mvp()
            if mvp is None:
                return None

            h = np.empty((pts.shape[0], 4), dtype=np.float64)
            h[:, :3] = pts
            h[:, 3] = 1.0
            clip = h @ mvp.T

            w = clip[:, 3]
            in_front = w > 1e-9
            if not in_front.any():
                return None

            ndc = np.empty((pts.shape[0], 2), dtype=np.float64)
            ndc[:, 0] = clip[:, 0] / np.where(in_front, w, 1.0)
            ndc[:, 1] = clip[:, 1] / np.where(in_front, w, 1.0)

            sx = (ndc[:, 0] * 0.5 + 0.5) * self.width()
            sy = (1.0 - (ndc[:, 1] * 0.5 + 0.5)) * self.height()

            d2 = (sx - pos.x()) ** 2 + (sy - pos.y()) ** 2
            d2[~in_front] = np.inf

            i = int(np.argmin(d2))
            if np.isfinite(d2[i]) and d2[i] <= (12.0 ** 2):   # 12 px tolerance
                return i
            return None

    return _PickableGLView


class _WedgeDialog(QDialog):
    """
    Popup for the right-click "Wedge slice from here" action. The clicked star
    fixes the wedge's centre direction (its galactic l, b); the user only picks
    two half-angles — how wide along the galactic plane, and how far north/south
    — so nobody has to reason in raw galactic coordinates.
    """
    def __init__(self, star_name, l0, b0, plane_init, ns_init, parent=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Wedge Slice"))
        self.setModal(True)
        self.setStyleSheet("QDialog{background:#0d0d1a;color:#ddd;}"
                           "QLabel{color:#ccc;}"
                           "QPushButton{background:#1a1a2e;color:#ccc;"
                           "border:1px solid #334;border-radius:4px;padding:5px 12px;}"
                           "QPushButton:hover{background:#222240;}")
        v = QVBoxLayout(self)
        v.setSpacing(10)
        v.setContentsMargins(14, 14, 14, 14)

        head = QLabel(self.tr("Slice a wedge centred on <b>{0}</b>").format(star_name))
        head.setWordWrap(True)
        v.addWidget(head)
        sub = QLabel(self.tr("direction: galactic l = {0:.1f}°,  b = {1:+.1f}°").format(l0, b0))
        sub.setStyleSheet("color:#89a; font-size:11px; font-family:monospace;")
        v.addWidget(sub)

        p_row = QHBoxLayout()
        p_lbl = QLabel(self.tr("Along plane  ±"))
        p_row.addWidget(p_lbl)
        self._sp_plane = QDoubleSpinBox()
        self._sp_plane.setRange(1.0, 90.0)
        self._sp_plane.setDecimals(0)
        self._sp_plane.setSuffix("°")
        self._sp_plane.setValue(plane_init)
        self._sp_plane.setToolTip(self.tr("Half-width in galactic longitude — how far the "
                                  "wedge opens left/right along the disk.\n90° = no "
                                  "longitude limit."))
        p_lbl.setToolTip(self._sp_plane.toolTip())
        p_row.addWidget(self._sp_plane)
        p_row.addStretch()
        v.addLayout(p_row)

        n_row = QHBoxLayout()
        n_lbl = QLabel(self.tr("North–south ±"))
        n_row.addWidget(n_lbl)
        self._sp_ns = QDoubleSpinBox()
        self._sp_ns.setRange(1.0, 90.0)
        self._sp_ns.setDecimals(0)
        self._sp_ns.setSuffix("°")
        self._sp_ns.setValue(ns_init)
        self._sp_ns.setToolTip(self.tr("Half-width in galactic latitude — how far the wedge "
                               "opens above/below the disk.\nKeep it small to slice a "
                               "flat structure edge-on."))
        n_lbl.setToolTip(self._sp_ns.toolTip())
        n_row.addWidget(self._sp_ns)
        n_row.addStretch()
        v.addLayout(n_row)

        tip = QLabel(self.tr("Radial depth is still set by the Radius / Min-distance "
                     "controls — combine a thin shell with a narrow wedge to "
                     "isolate a structure."))
        tip.setWordWrap(True)
        tip.setStyleSheet("color:#667; font-size:10px;")
        v.addWidget(tip)

        b_row = QHBoxLayout()
        b_row.addStretch()
        ok = QPushButton(self.tr("Slice"))
        ok.clicked.connect(self.accept)
        cancel = QPushButton(self.tr("Cancel"))
        cancel.clicked.connect(self.reject)
        b_row.addWidget(ok)
        b_row.addWidget(cancel)
        v.addLayout(b_row)

    def plane_half(self) -> float:
        return float(self._sp_plane.value())

    def ns_half(self) -> float:
        return float(self._sp_ns.value())


class StellarNeighborhoodTab(QWidget):
    """
    Interactive 3D view of every Gaia DR3 star with a usable parallax inside a
    user-chosen radius. Sun at the origin, galactic plane in XY, +Z toward the
    north galactic pole.
    """

    # Emitted when the user asks to see a star's XP spectrum. The dialog owns
    # the Spectrum Viewer tab, so it handles the actual switch + lookup.
    # object, NOT int: PyQt6 maps a bare `int` signal arg to a 32-bit C++ int,
    # which silently truncates every 64-bit Gaia DR3 source_id.
    spectrumRequested = _Signal(object)   # gaia source_id (Python int, 64-bit)
    # The neighborhood extract is missing and the user wants it: the dialog
    # owns the Astrometry tab, so it takes them to that row's Install button.
    installRequested = _Signal()

    # Opens small on purpose: within a few parsecs there are only a handful of
    # stars, so the first render is instant and obviously correct (you should
    # recognise the names). Expand from there.
    DEFAULT_RADIUS_PC   = 3.0
    DEFAULT_MAX_POINTS  = 2_000_000
    MAX_POINTS_HARD_CAP = 15_000_000   # driver-safe ceiling; VBO size and
                                       # single-frame pan cost climb hard
                                       # past this on integrated GPUs
    TABLE_ROWS          = 300
    # Ceiling on stars we'll fetch+decompress spectra for. Each costs a PK
    # lookup and a zlib.decompress; 20k is a couple of seconds, millions is not
    # happening. Spent on the brightest stars, where colour actually reads.
    MAX_SPECTRUM_STARS = 20_000

    def __init__(self, parent=None):
        super().__init__(parent)
        self._data: Optional[Dict[str, np.ndarray]] = None
        self._worker: Optional[_NeighborhoodLoadWorker] = None
        self._selected_idx: Optional[int] = None

        # True-colour state. _spec_rgb/_spec_found are aligned with self._data.
        self._colour_worker: Optional[_SpectrumColourWorker] = None
        self._spec_rgb:   Optional[np.ndarray] = None    # (N,3) float32
        self._spec_found: Optional[np.ndarray] = None    # (N,) bool
        # source_id -> rgb, so re-entering the mode (or reloading the same
        # radius) doesn't re-decompress spectra we've already integrated.
        self._colour_cache: Dict[int, np.ndarray] = {}
        # Gaia release the loaded source_ids belong to (the extract's). Every
        # lookup by id in another library file is pinned to it.
        self._data_release: Optional[str] = None
        # True when the Gaia neighborhood extract isn't installed and we're
        # rendering the hardcoded naked-eye stars alone.
        self._gaia_missing = False

        # Asterism overlay state (constellations in true 3D). Independent of the
        # Gaia layer; while active it owns the view and Gaia loading is paused.
        self._asterism_active = False
        self._aster_xyz: Optional[np.ndarray] = None
        self._aster_cache: Dict[str, tuple] = {}
        self._aster_scatter = None
        self._aster_lines = None
        self._aster_labels: List = []

        # Angular wedge slice, set from a star's right-click menu. Persists as a
        # filter until cleared; anchored on a direction, so radius changes keep it.
        self._wedge: Optional[tuple] = None       # (l0, b0, half_l, half_b) deg
        self._wedge_active = False
        self._suppress_fit = False                # keep viewpoint after slicing

        # User-adjustable render cap. Kept as an instance attribute so worker
        # calls use the current value; persisted across sessions.
        try:
            saved = int(QSettings("SetiAstro", "SASpro").value(
                "gaia/neighborhood/max_points", self.DEFAULT_MAX_POINTS))
        except Exception:
            saved = self.DEFAULT_MAX_POINTS
        self.MAX_POINTS = max(10_000, min(saved, self.MAX_POINTS_HARD_CAP))

        # The GL widget is created lazily, on first show. Constructing a
        # QOpenGLWidget is what can force Qt to recreate the top-level native
        # window (destroying dock layouts), so we don't do it just because the
        # Gaia dialog was opened — only when this tab is actually visited.
        self._view = None
        self._grid = None
        self._scatter = None
        self._sun = None
        self._marker = None
        self._droplines = None
        self._axes = None
        self._axis_labels = []
        self._tick_labels = []
        self._gl_ready = False
        self._view_slot = None
        self._view_container = None
        self._view_placeholder = None
        self._gl_build_count = 0

        self._reload_timer = QTimer(self)
        self._reload_timer.setSingleShot(True)
        self._reload_timer.setInterval(300)
        self._reload_timer.timeout.connect(self._reload)

        self._build_ui()

    def showEvent(self, ev):
        super().showEvent(ev)
        if not _has_gl():
            return
        # First visit to this tab builds the GL view. That is when Qt rebuilds
        # the dialog's native window — a one-off flicker of *this dialog*,
        # which is the price of not flickering the SASpro main window.
        # _ensure_gl() is idempotent; later visits do nothing.
        self._ensure_gl()
        busy = self._worker is not None and self._worker.isRunning()
        if self._data is None and not busy:
            self._reload()

    def _ensure_gl(self):
        """
        Build the OpenGL view on first display of this tab.

        _gl_ready is set FIRST, not last: addWidget() and the pyqtgraph item
        constructors can pump the event loop, which could re-deliver showEvent
        and re-enter this method before it finished. Setting the flag up front
        makes that a no-op instead of a second stacked viewport.
        """
        if self._gl_ready or not _has_gl():
            return
        gl = _gl()
        _view_cls = _pickable_gl_view_cls()
        if gl is None or _view_cls is None:
            return
        self._gl_ready = True

        self._gl_build_count = getattr(self, "_gl_build_count", 0) + 1
        if self._gl_build_count > 1:
            print(f"[Neighborhood] WARNING: _ensure_gl ran "
                  f"{self._gl_build_count}x — this should never happen")

        # Nuke whatever is in the container (placeholder, or a stale view).
        while self._view_slot.count():
            item = self._view_slot.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        self._view_placeholder = None

        self._view = _view_cls()
        self._view.setMinimumSize(280, 260)
        self._view.setCameraPosition(distance=self.DEFAULT_RADIUS_PC * 3.0)
        self._view.pointPicked.connect(self._on_point_picked)
        self._view.pointRightClicked.connect(self._on_point_right_clicked)

        self._grid = gl.GLGridItem()
        self._view.addItem(self._grid)

        # Drop lines: a vertical segment from each star down to the galactic
        # plane (z=0). Without them a 3D scatter is genuinely ambiguous — a
        # star high on screen could be far above the plane or merely distant.
        # mode='lines' means each consecutive vertex PAIR is one segment.
        self._droplines = gl.GLLinePlotItem(
            pos=np.zeros((0, 3), dtype=np.float32), mode="lines",
            width=1.0, antialias=True)
        self._view.addItem(self._droplines)

        # Galactic axes: +X to the galactic centre, +Y along galactic rotation
        # (l = 90°), +Z to the north galactic pole. The grid is the galactic
        # midplane — NOT the ecliptic, which sits ~60° to it.
        self._axes = gl.GLLinePlotItem(
            pos=np.zeros((0, 3), dtype=np.float32), mode="lines",
            width=2.0, antialias=True)
        self._view.addItem(self._axes)

        self._axis_labels = []
        for _ in range(4):
            t = gl.GLTextItem(pos=np.zeros(3), text="", color=(150, 170, 200, 255))
            self._view.addItem(t)
            self._axis_labels.append(t)

        # Distance tick labels along +X and +Y. A fixed pool — GLTextItem has no
        # cheap add/remove, and the tick count only ever varies between ~4 and 6
        # (grid step is r/5). Unused slots get an empty string.
        self._tick_labels = []
        for _ in range(self.MAX_TICK_LABELS):
            t = gl.GLTextItem(pos=np.zeros(3), text="", color=(110, 125, 150, 255))
            self._view.addItem(t)
            self._tick_labels.append(t)

        self._scatter = gl.GLScatterPlotItem(
            pos=np.zeros((0, 3), dtype=np.float32), pxMode=True)
        self._view.addItem(self._scatter)

        # Asterism overlay: lines added before points so stars draw on top of
        # their connectors, plus a text-label pool (one slot per star).
        self._aster_lines = gl.GLLinePlotItem(
            pos=np.zeros((0, 3), dtype=np.float32), mode="lines",
            width=2.0, antialias=True)
        self._view.addItem(self._aster_lines)
        self._aster_scatter = gl.GLScatterPlotItem(
            pos=np.zeros((0, 3), dtype=np.float32), pxMode=True)
        self._view.addItem(self._aster_scatter)
        self._aster_labels = []
        for _ in range(self.MAX_ASTERISM_STARS):
            t = gl.GLTextItem(pos=np.zeros(3), text="", color=(220, 230, 255, 255))
            self._view.addItem(t)
            self._aster_labels.append(t)

        # Sun marker at the origin
        self._sun = gl.GLScatterPlotItem(
            pos=np.zeros((1, 3), dtype=np.float32),
            color=np.array([[1.0, 0.92, 0.35, 1.0]], dtype=np.float32),
            size=np.array([16.0], dtype=np.float32), pxMode=True)
        self._view.addItem(self._sun)

        # Highlight for the selected star
        self._marker = gl.GLScatterPlotItem(
            pos=np.zeros((0, 3), dtype=np.float32),
            color=np.array([[0.35, 1.0, 1.0, 1.0]], dtype=np.float32),
            size=np.array([18.0], dtype=np.float32), pxMode=True)
        self._view.addItem(self._marker)

        self._view_slot.addWidget(self._view)

    # ── UI ────────────────────────────────────────────────────────────────

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)

        if not _has_gl():
            msg = QLabel(
                self.tr("<b>3D view unavailable.</b><br><br>The Stellar Neighborhood Explorer needs <code>pyqtgraph.opengl</code> and <code>PyOpenGL</code>.<br><br><span style='color:#a66;'>Import error: {0}</span><br><br>Install with:<br><code>pip install PyOpenGL</code>").format(_gl_import_error())
            )
            msg.setWordWrap(True)
            msg.setAlignment(Qt.AlignmentFlag.AlignCenter)
            msg.setStyleSheet("color:#aab; font-size:12px;")
            root.addWidget(msg, stretch=1)
            return

        body = QSplitter(Qt.Orientation.Horizontal)
        body.setChildrenCollapsible(False)
        body.setHandleWidth(6)
        body.setStyleSheet(
            "QSplitter::handle { background:#1a1a2e; }"
            "QSplitter::handle:hover { background:#2a2a4e; }")
        self._splitter = body
        root.addWidget(body, stretch=1)

        # ── 3D view container (filled lazily on first show) ──
        # A real QWidget, not a bare layout: we clear its layout before
        # inserting the GL view, so a second _ensure_gl() can never stack a
        # second viewport on top of the first.
        self._view_container = QWidget()
        self._view_container.setMinimumSize(280, 260)
        self._view_slot = QVBoxLayout(self._view_container)
        self._view_slot.setContentsMargins(0, 0, 0, 0)

        self._view_placeholder = QLabel(self.tr("Initialising 3D view…"))
        self._view_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._view_placeholder.setStyleSheet(
            "color:#556; font-size:12px; background:#0a0a12; "
            "border:1px solid #2a2a3e; border-radius:4px;")
        self._view_slot.addWidget(self._view_placeholder)
        body.addWidget(self._view_container)

        # ── side panel ──
        # QSplitter takes widgets, not layouts — so the side column gets a host
        # widget. Everything below still does side.addWidget(...) unchanged.
        self._side_container = QWidget()
        side = QVBoxLayout(self._side_container)
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(8)

        # The side stack (controls + table + info + buttons) has a ~500px natural
        # minimum that cannot compress. Scroll it rather than letting it dictate
        # the dialog's height.
        self._side_scroll = QScrollArea()
        self._side_scroll.setWidgetResizable(True)
        self._side_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._side_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._side_scroll.setStyleSheet("QScrollArea { background: transparent; }")
        self._side_scroll.setWidget(self._side_container)
        self._side_scroll.setMinimumWidth(300)
        body.addWidget(self._side_scroll)

        # 3D view gets the growth; the side panel keeps its width on resize.
        body.setStretchFactor(0, 3)
        body.setStretchFactor(1, 1)

        ctrl = QFrame()
        ctrl.setStyleSheet("QFrame { border:1px solid #2a2a3e; border-radius:6px; "
                           "background:#12121f; }")
        cl = QVBoxLayout(ctrl)
        cl.setContentsMargins(10, 10, 10, 10)
        cl.setSpacing(6)

        # region shape
        sh_row = QHBoxLayout()
        sh_lbl = QLabel(self.tr("Region:"))
        sh_row.addWidget(sh_lbl)
        self._combo_shape = QComboBox()
        self._combo_shape.addItems([self.tr("Sphere (radius)"), self.tr("Cube (fills the grid)")])
        self._combo_shape.setToolTip(
            self.tr("Sphere: every star within the radius of the Sun.\n"
            "Cube: an axis-aligned box of half-side = the value below, centred\n"
            "on the Sun. Fills the square grid's corners a sphere leaves empty —\n"
            "the box spans ±value on each axis and matches the drawn grid."))
        sh_lbl.setToolTip(self._combo_shape.toolTip())
        self._combo_shape.currentIndexChanged.connect(self._on_shape_changed)
        sh_row.addWidget(self._combo_shape, stretch=1)
        cl.addLayout(sh_row)

        # radius
        r_row = QHBoxLayout()
        self._lbl_radius = QLabel(self.tr("Radius (pc):"))
        r_row.addWidget(self._lbl_radius)
        self._spin_radius = QDoubleSpinBox()
        # The Gaia data stops at the library's max_pc (DR3 extract 300 pc, DR4
        # tiers 1 kpc), but the hardcoded bright stars run out to ~680 pc
        # (Arneb). Allow the radius past the DR3 limit; the status line says
        # what you are and aren't seeing out there.
        self._spin_radius.setRange(0.5, 1000.0)
        self._spin_radius.setDecimals(1)
        self._spin_radius.setSingleStep(1.0)
        self._spin_radius.setValue(self.DEFAULT_RADIUS_PC)
        self._spin_radius.setToolTip(self.tr(
            "How far from the Sun to show stars, in parsecs (1 pc is about 3.26 light years); half the box "
            "side in Cube mode. The Gaia data stops at {0:.0f} pc: beyond it only naked-eye stars are shown."
        ).format(get_neighborhood_library().max_pc()))
        self._lbl_radius.setToolTip(self._spin_radius.toolTip())
        self._spin_radius.valueChanged.connect(self._schedule_reload)
        r_row.addWidget(self._spin_radius)
        r_row.addStretch()
        cl.addLayout(r_row)

        preset_row = QHBoxLayout()
        preset_row.setSpacing(4)
        for pc in (3, 10, 25, 50, 100, 300, 1000):
            b = QPushButton(str(pc))
            b.setFixedWidth(38)
            b.setStyleSheet("QPushButton{background:#1a1a2e;color:#9ab;border:1px solid "
                            "#334;border-radius:3px;padding:2px;font-size:10px;}"
                            "QPushButton:hover{background:#222240;color:#cde;}")
            b.clicked.connect(lambda _=False, v=pc: self._spin_radius.setValue(float(v)))
            b.setToolTip(self.tr("Set the radius to {0} pc").format(pc))
            preset_row.addWidget(b)
        preset_row.addStretch()
        cl.addLayout(preset_row)

        # minimum distance -> carve a shell (e.g. 200–220 pc) instead of a solid
        # region from the Sun outward.
        mn_row = QHBoxLayout()
        self._chk_min = QCheckBox(self.tr("Min dist (pc):"))
        self._chk_min.setChecked(False)
        self._chk_min.setToolTip(
            self.tr("Exclude everything closer than this, leaving a shell between the\n"
            "min distance and the radius. Slice out (say) 200–220 pc to see\n"
            "where a structure actually lives instead of burying it under all\n"
            "the foreground stars."))
        self._chk_min.toggled.connect(self._schedule_reload)
        mn_row.addWidget(self._chk_min)
        self._spin_min = QDoubleSpinBox()
        self._spin_min.setRange(0.0, 1000.0)
        self._spin_min.setDecimals(1)
        self._spin_min.setSingleStep(1.0)
        self._spin_min.setValue(0.0)
        self._spin_min.setToolTip(self._chk_min.toolTip())
        self._spin_min.valueChanged.connect(self._schedule_reload)
        mn_row.addWidget(self._spin_min)
        mn_row.addStretch()
        cl.addLayout(mn_row)

        # ruwe
        q_row = QHBoxLayout()
        self._chk_ruwe = QCheckBox(self.tr("Max RUWE:"))
        self._chk_ruwe.setChecked(True)
        self._chk_ruwe.toggled.connect(self._schedule_reload)
        q_row.addWidget(self._chk_ruwe)
        self._spin_ruwe = QDoubleSpinBox()
        self._spin_ruwe.setRange(1.0, 10.0)
        self._spin_ruwe.setDecimals(2)
        self._spin_ruwe.setSingleStep(0.1)
        self._spin_ruwe.setValue(1.4)
        _ruwe_tip = self.tr(
            "Hide stars whose Gaia position fit is poor (RUWE above this), often unresolved binaries with "
            "unreliable distances. 1.4 is the standard cut; higher keeps more stars.")
        self._chk_ruwe.setToolTip(_ruwe_tip)
        self._spin_ruwe.setToolTip(_ruwe_tip)
        self._spin_ruwe.valueChanged.connect(self._schedule_reload)
        q_row.addWidget(self._spin_ruwe)
        q_row.addStretch()
        cl.addLayout(q_row)

        # magnitude cut
        m_row = QHBoxLayout()
        self._chk_mag = QCheckBox(self.tr("Max G mag:"))
        self._chk_mag.setChecked(False)
        self._chk_mag.toggled.connect(self._schedule_reload)
        m_row.addWidget(self._chk_mag)
        self._spin_mag = QDoubleSpinBox()
        self._spin_mag.setRange(-2.0, 22.0)
        self._spin_mag.setDecimals(1)
        self._spin_mag.setSingleStep(0.5)
        self._spin_mag.setValue(12.0)
        _mag_tip = self.tr(
            "Show only stars brighter than this Gaia G magnitude, as seen from Earth (lower = fewer, "
            "brighter stars). Saves loading millions of faint dwarfs when you want the bright ones.")
        self._chk_mag.setToolTip(_mag_tip)
        self._spin_mag.setToolTip(_mag_tip)
        self._spin_mag.valueChanged.connect(self._schedule_reload)
        m_row.addWidget(self._spin_mag)
        m_row.addStretch()
        cl.addLayout(m_row)

        # colour mode
        c_row = QHBoxLayout()
        c_lbl = QLabel(self.tr("Colour by:"))
        c_row.addWidget(c_lbl)
        self._combo_color = QComboBox()
        self._combo_color.addItems([self.tr("Absolute G (luminosity)"),
                                    self.tr("Apparent G"), self.tr("Distance"),
                                    self.tr("XP Spectrum (true colour)")])
        self._combo_color.setToolTip(self.tr(
            "Absolute G: luminous stars blue-white, dim ones orange. Apparent G: the same by brightness "
            "from Earth. Distance: near blue-white, far orange. XP Spectrum: true color from Gaia spectra "
            "(needs a Spectrum Library tier)."))
        c_lbl.setToolTip(self._combo_color.toolTip())
        self._combo_color.currentIndexChanged.connect(self._on_color_mode_changed)
        c_row.addWidget(self._combo_color, stretch=1)
        cl.addLayout(c_row)

        # asterism overlay
        a_row = QHBoxLayout()
        a_lbl = QLabel(self.tr("Asterism:"))
        a_row.addWidget(a_lbl)
        self._combo_asterism = QComboBox()
        self._combo_asterism.addItem(self.tr("— none —"))
        for nm in ASTERISM_ORDER:
            self._combo_asterism.addItem(nm)
        self._combo_asterism.setToolTip(
            self.tr("Overlay a familiar constellation with its stars at their real\n"
            "distances and the connecting lines drawn in true 3D. The pattern\n"
            "only lines up from the Sun's viewpoint — orbit to see how far apart\n"
            "the stars actually are. (These stars are too bright for Gaia, so\n"
            "their positions are hardcoded from Hipparcos/Gaia parallaxes.)"))
        a_lbl.setToolTip(self._combo_asterism.toolTip())
        # Connect AFTER populating so filling the list doesn't fire the handler.
        self._combo_asterism.currentIndexChanged.connect(self._on_asterism_changed)
        a_row.addWidget(self._combo_asterism, stretch=1)
        self._btn_earth_view = QPushButton(self.tr("Earth View"))
        self._btn_earth_view.setEnabled(False)
        self._btn_earth_view.setToolTip(
            self.tr("Snap the camera to the Sun, looking toward the asterism — the 3D\n"
            "lines collapse into the flat shape you see from Earth. Then orbit\n"
            "to watch the stars pull apart in depth."))
        self._btn_earth_view.clicked.connect(self._asterism_earth_view)
        a_row.addWidget(self._btn_earth_view)
        cl.addLayout(a_row)

        # render cap
        rc_row = QHBoxLayout()
        rc_lbl = QLabel(self.tr("Render cap:"))
        rc_row.addWidget(rc_lbl)
        self._spin_max_points = QSpinBox()
        self._spin_max_points.setRange(10_000, self.MAX_POINTS_HARD_CAP)
        self._spin_max_points.setSingleStep(100_000)
        self._spin_max_points.setGroupSeparatorShown(True)
        self._spin_max_points.setSuffix(self.tr(" stars"))
        self._spin_max_points.setValue(self.MAX_POINTS)
        self._spin_max_points.setToolTip(
            self.tr("Maximum stars to fetch, decompress and render.\n"
            "Larger values cost RAM (~64 bytes per star for positions +\n"
            "colours) and GPU upload time. Values above a few million may\n"
            "stutter on integrated GPUs and take tens of seconds to draw.")
        )
        rc_lbl.setToolTip(self._spin_max_points.toolTip())
        self._spin_max_points.editingFinished.connect(self._on_max_points_changed)
        rc_row.addWidget(self._spin_max_points)
        rc_row.addStretch()
        cl.addLayout(rc_row)

        # point size
        s_row = QHBoxLayout()
        s_lbl = QLabel(self.tr("Point size:"))
        s_row.addWidget(s_lbl)
        self._slider_size = QSlider(Qt.Orientation.Horizontal)
        self._slider_size.setRange(10, 120)
        self._slider_size.setValue(40)
        self._slider_size.setToolTip(self.tr("Size of the star dots; brighter stars are always drawn bigger. "
                                             "Right = larger dots."))
        s_lbl.setToolTip(self._slider_size.toolTip())
        self._slider_size.valueChanged.connect(self._recolor)
        s_row.addWidget(self._slider_size, stretch=1)
        cl.addLayout(s_row)

        # Depth cues
        v_row = QHBoxLayout()
        self._chk_droplines = QCheckBox(self.tr("Drop lines"))
        self._chk_droplines.setChecked(True)
        self._chk_droplines.setToolTip(
            self.tr("Vertical line from each star down to the galactic plane.\n"
            "Without it, height above the plane and distance from you\n"
            "are visually indistinguishable."))
        self._chk_droplines.toggled.connect(lambda _=False: self._recolor())
        v_row.addWidget(self._chk_droplines)

        self._chk_axes = QCheckBox(self.tr("Galactic axes"))
        self._chk_axes.setChecked(True)
        self._chk_axes.setToolTip(
            self.tr("Red   — toward the galactic centre (l=0°)\n"
            "Green — the direction the Sun is moving in its galactic orbit (l=90°)\n"
            "Blue  — galactic north\n"
            "Yellow— the Sun's own rotation axis (a tilt, not a motion)\n\n"
            "The grid is the galactic midplane, inclined ~60° to the ecliptic —\n"
            "it is not the plane the planets orbit in."))
        self._chk_axes.toggled.connect(lambda _=False: self._update_axes())
        v_row.addWidget(self._chk_axes)

        self._chk_ticks = QCheckBox(self.tr("Scale ticks"))
        self._chk_ticks.setChecked(True)
        self._chk_ticks.setToolTip(
            self.tr("Label each grid ring with its distance from the Sun, in parsecs.\n"
            "Grid spacing is one fifth of the current radius."))
        self._chk_ticks.toggled.connect(lambda _=False: self._update_tick_labels())
        v_row.addWidget(self._chk_ticks)

        v_row.addStretch()
        cl.addLayout(v_row)

        btn_row = QHBoxLayout()
        btn_reset = QPushButton(self.tr("Reset View"))
        btn_reset.setToolTip(self.tr("Recenter on the Sun and restore the default "
                             "angle and zoom for the current radius."))
        btn_reset.clicked.connect(self._reset_view)
        btn_row.addWidget(btn_reset)
        btn_fit = QPushButton(self.tr("Fit View"))
        btn_fit.setToolTip(self.tr("Rescale zoom and grid to the current radius "
                           "without changing the camera angle."))
        btn_fit.clicked.connect(self._fit_view)
        btn_row.addWidget(btn_fit)
        btn_reload = QPushButton(self.tr("Reload"))
        btn_reload.setToolTip(self.tr("Load the stars again with the current settings. The radius and cut "
                                      "controls already reload by themselves."))
        btn_reload.clicked.connect(self._reload)
        btn_row.addWidget(btn_reload)
        self._btn_clear_wedge = QPushButton(self.tr("Clear Wedge"))
        self._btn_clear_wedge.setEnabled(False)
        self._btn_clear_wedge.setToolTip(
            self.tr("Remove the wedge slice and show the full field again. To make one, right-click a star "
                    "and choose Wedge slice from here."))
        self._btn_clear_wedge.clicked.connect(self._clear_wedge)
        btn_row.addWidget(self._btn_clear_wedge)
        cl.addLayout(btn_row)

        side.addWidget(ctrl)

        self._status = QLabel("")
        self._status.setWordWrap(True)
        self._status.setStyleSheet("color:#668; font-size:11px;")
        side.addWidget(self._status)
        # Shown only while no Gaia neighborhood source is installed (_reload).
        self._btn_get_extract = QPushButton(self.tr("Install Gaia Stars…"))
        self._btn_get_extract.setToolTip(self.tr(
            "Takes you to the Bright (G < 17) row on the Astrometry tab. That group holds the Gaia "
            "stars this view shows: every reliable star within 300 pc, and the brighter ones out "
            "to 1,000 pc."))
        self._btn_get_extract.clicked.connect(lambda _=False: self.installRequested.emit())
        self._btn_get_extract.setVisible(False)
        side.addWidget(self._btn_get_extract, 0, Qt.AlignmentFlag.AlignLeft)

        # nearest-star table
        self._table = QTableWidget(0, 4)
        self._table.setHorizontalHeaderLabels([self.tr("star"), self.tr("dist (pc)"), self.tr("mag"), "RUWE"])
        self._table.verticalHeader().setVisible(False)
        self._table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._table.setStyleSheet(
            "QTableWidget{background:#0a0a18;color:#9ab;border:1px solid #2a2a3e;"
            "font-size:11px;gridline-color:#1a1a2e;}"
            "QHeaderView::section{background:#12121f;color:#778;border:none;padding:3px;}")
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.itemSelectionChanged.connect(self._on_table_select)
        self._table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._table.customContextMenuRequested.connect(self._on_table_context_menu)
        self._table.setToolTip(self.tr(
            "The nearest {0} stars, by distance. Click a row to mark the star in the 3D view; right-click "
            "it for its spectrum, SIMBAD and the wedge slice.").format(self.TABLE_ROWS))
        side.addWidget(self._table, stretch=1)

        # selected-star info
        self._info = QTextEdit()
        self._info.setReadOnly(True)
        self._info.setMinimumHeight(72)
        self._info.setMaximumHeight(96)
        self._info.setStyleSheet(
            "background:#0a0a18; color:#99aacc; border:1px solid #2a2a3e; "
            "font-size:11px; font-family:monospace;")
        side.addWidget(self._info)

        sb_row = QHBoxLayout()
        self._btn_simbad = QPushButton(self.tr("Resolve in SIMBAD"))
        self._btn_simbad.setEnabled(False)
        self._btn_simbad.setToolTip(self.tr(
            "Look up the selected star in SIMBAD (needs internet) and add its name and type to the box "
            "above. Click a star in the view or the table first."))
        self._btn_simbad.clicked.connect(self._resolve_simbad)
        sb_row.addWidget(self._btn_simbad)
        self._btn_simbad_web = QPushButton(self.tr("Open in browser"))
        self._btn_simbad_web.setEnabled(False)
        self._btn_simbad_web.setToolTip(self.tr(
            "Open the selected star's SIMBAD page in your web browser. Click a star in the view or the "
            "table first."))
        self._btn_simbad_web.clicked.connect(self._open_simbad_web)
        sb_row.addWidget(self._btn_simbad_web)
        side.addLayout(sb_row)

        note = QLabel(
            self.tr("Drag to orbit · scroll to zoom · Ctrl+drag (Cmd on a Mac) to pan · click a star to "
            "select it · right-click a star for its spectrum, SIMBAD and wedge slice.<br>"
            "<span style='color:#886;'>Gaia saturates below G≈3, so the naked-eye stars "
            "(Sirius, Alpha Cen, Vega, Procyon…) carry distances and colours derived from "
            "other catalogues — Hipparcos parallaxes and B–V photometry via SIMBAD — rather "
            "than from Gaia astrometry.</span>"))
        note.setWordWrap(True)
        note.setStyleSheet("color:#667; font-size:10px;")
        note.setMaximumHeight(44)
        note.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._restore_splitter()
        body.splitterMoved.connect(lambda *_: self._save_splitter())        
        root.addWidget(note)

    _SPLIT_KEY = "gaia_neighborhood/splitter_state"

    def _save_splitter(self):
        try:
            QSettings("SetiAstro", "SASpro").setValue(
                self._SPLIT_KEY, self._splitter.saveState())
        except Exception:
            pass

    def _restore_splitter(self):
        try:
            st = QSettings("SetiAstro", "SASpro").value(self._SPLIT_KEY)
            if st:
                self._splitter.restoreState(st)
                return
        except Exception:
            pass
        # First run: give the 3D view ~70% of the width.
        self._splitter.setSizes([700, 300])

    # ── loading ───────────────────────────────────────────────────────────

    def _schedule_reload(self):
        self._reload_timer.start()

    def _on_shape_changed(self, index: int):
        self._lbl_radius.setText(self.tr("Half-size (pc):") if index == 1 else self.tr("Radius (pc):"))
        self._schedule_reload()

    def _empty_gaia(self) -> Dict[str, np.ndarray]:
        """Zero Gaia rows, correct dtypes — so _merge_bright has something to append to."""
        return {
            "source_id": np.empty(0, dtype=np.int64),
            "xyz":       np.empty((0, 3), dtype=np.float32),
            "dist_pc":   np.empty(0, dtype=np.float32),
            "gmag":      np.empty(0, dtype=np.float32),
            "ruwe":      np.empty(0, dtype=np.float32),
            "ra":        np.empty(0, dtype=np.float64),
            "dec":       np.empty(0, dtype=np.float64),
        }

    def _reload(self):
        # Never load before the GL view exists — showEvent triggers the first
        # load once _ensure_gl() has run.
        if not _has_gl() or not self._gl_ready:
            return
        # An asterism overlay owns the view while it's up — freeze Gaia loading
        # so radius/cut changes don't yank the camera off the constellation.
        if getattr(self, "_asterism_active", False):
            return
        self._active_shape = (
            "cube" if self._combo_shape.currentIndex() == 1 else "sphere")

        # Inner radius for shell slicing (None = solid region from the Sun out).
        min_pc = self._spin_min.value() if self._chk_min.isChecked() else None
        if min_pc is not None and min_pc >= self._spin_radius.value():
            self._data = None
            self._status.setText(self.tr("Min distance ≥ radius — nothing to show. "
                                 "Lower the min or raise the radius."))
            self._set_points(None)
            return

        lib = get_neighborhood_library()

        if not lib.is_installed():
            # No Gaia extract — but the hardcoded bright stars stand alone.
            # Render them rather than showing an empty box: at 10 pc that is
            # still Alpha Cen, Sirius, Procyon, Vega, Altair, Fomalhaut.
            self._gaia_missing = True
            self._btn_get_extract.setVisible(True)
            self._on_loaded(self._empty_gaia())
            return

        self._gaia_missing = False
        self._btn_get_extract.setVisible(False)

        if self._worker is not None and self._worker.isRunning():
            return

        self._status.setText(self.tr("Loading…"))
        QApplication.processEvents()

        max_ruwe = self._spin_ruwe.value() if self._chk_ruwe.isChecked() else None
        max_mag  = self._spin_mag.value()  if self._chk_mag.isChecked()  else None

        wedge = self._wedge if self._wedge_active else None
        self._worker = _NeighborhoodLoadWorker(
            self._spin_radius.value(), self._active_shape, max_ruwe, max_mag,
            self.MAX_POINTS, min_pc=min_pc, wedge=wedge, parent=None)
        self._worker.loaded.connect(self._on_loaded)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_max_points_changed(self):
        v = int(self._spin_max_points.value())
        if v == self.MAX_POINTS:
            return
        # One-time warning above the "reasonable" band; users who cranked it
        # to 8M and forgot get reminded rather than silently freezing their
        # session on the next reload.
        SOFT_WARN = 5_000_000
        if v > SOFT_WARN and not getattr(self, "_ack_render_cap_high", False):
            from setiastro.saspro.widgets.action_prompt import Action, ask_action
            ret = ask_action(
                self, self.tr("High render cap"),
                self.tr("Rendering {0:,} stars can use several hundred MB of RAM and may take tens of seconds to draw and pan smoothly, especially on integrated graphics.").format(v),
                [Action("keep", self.tr("Keep {0:,}").format(self.MAX_POINTS), "recommended",
                        self.tr("Leaves the render cap where it was.")),
                 Action("raise", self.tr("Render {0:,} Stars").format(v), "advanced",
                        self.tr("Raises the cap; drawing and panning may be slow on integrated "
                                "graphics."))])
            if ret != "raise":
                self._spin_max_points.blockSignals(True)
                self._spin_max_points.setValue(self.MAX_POINTS)
                self._spin_max_points.blockSignals(False)
                return
            self._ack_render_cap_high = True
        self.MAX_POINTS = v
        try:
            QSettings("SetiAstro", "SASpro").setValue(
                "gaia/neighborhood/max_points", v)
        except Exception:
            pass
        self._schedule_reload()

    def _on_failed(self, msg: str):
        self._status.setText(self.tr("Load failed: {0}").format(msg))
        self._worker = None

    def _on_loaded(self, data: dict):
        self._worker = None

        # Pop first: _merge_bright concatenates every value as an array.
        release = data.pop("gaia_release", None)
        if release != self._data_release:
            # Cached colours are keyed by source_id, and an id from one
            # release can name a different star in another.
            self._colour_cache.clear()
        self._data_release = release

        # The old rgb/found arrays are indexed by position in the *previous*
        # star list — meaningless now. The source_id cache survives, so nothing
        # already integrated has to be recomputed.
        if self._colour_worker is not None and self._colour_worker.isRunning():
            self._colour_worker.cancel()
            self._colour_worker.wait(1500)
        self._colour_worker = None
        self._spec_rgb = None
        self._spec_found = None

        # Fold in the bright stars Gaia can't see. Done here rather than in the
        # worker so the merge is cheap and always reflects the current radius.
        shape = getattr(self, "_active_shape", "sphere")
        min_pc = self._spin_min.value() if self._chk_min.isChecked() else None
        wedge = self._wedge if self._wedge_active else None
        data = _merge_bright(data, self._spin_radius.value(), shape, min_pc, wedge)

        self._data = data
        n = len(data["source_id"])
        n_bright = int(data["is_bright"].sum())

        truncated = (n >= self.MAX_POINTS)
        cuts = []
        if self._chk_ruwe.isChecked():
            cuts.append(f"RUWE<{self._spin_ruwe.value():.2f}")
        if self._chk_mag.isChecked():
            cuts.append(f"G≤{self._spin_mag.value():.1f}")
        cut_str = ("  ·  " + ", ".join(cuts)) if cuts else ""

        r = self._spin_radius.value()
        if min_pc is not None and min_pc > 0.0:
            if shape == "cube":
                region = self.tr("{0:.1f}–{1:.1f} pc cube shell").format(min_pc, r)
            else:
                region = self.tr("{0:.1f}–{1:.1f} pc shell").format(min_pc, r)
        else:
            region = self.tr("±{0:.1f} pc cube").format(r) if shape == "cube" else f"{r:.1f} pc"
        if wedge is not None:
            l0, b0, hl, hb = wedge
            region += self.tr(", wedge l={0:.0f}°±{1:.0f}° b={2:+.0f}°±{3:.0f}°").format(l0, hl, b0, hb)

        if n == 0:
            if self._gaia_missing and load_bright_stars() is None:
                self._status.setText(
                    self.tr("Nothing to show: the neighborhood library isn't installed (Astrometry tab) and bright_stars_3d.py is missing ({0}).").format(_BRIGHT_LOAD_ERROR))
            elif self._gaia_missing:
                self._status.setText(
                    self.tr("No stars within {0}. Install the Bright group on the Astrometry tab for Gaia's nearby stars.").format(region))
            else:
                self._status.setText(self.tr("No stars within {0} matching the cuts.").format(region))
            self._set_points(data)
            self._fill_table(data)
            if getattr(self, "_suppress_fit", False):
                self._suppress_fit = False
            else:
                self._fit_view()
            return

        extra = ""
        if self._gaia_missing:
            extra = self.tr("  ·  Gaia neighborhood library not installed — showing only "
                            "naked-eye stars. Install it on the Astrometry tab.")
        elif n_bright:
            extra = self.tr("  ·  incl. {0} naked-eye stars (distances from Hipparcos)").format(n_bright)
        reach = get_neighborhood_library().max_pc()
        if r > reach and not self._gaia_missing:
            extra += self.tr("  ·  ⚠ beyond {0:.0f} pc only the "
                             "naked-eye stars are plotted").format(reach)
        self._status.setText(
            self.tr("{0:,} stars within {1}{2}{3}").format(n, region, cut_str, extra)
            + (self.tr("  ·  ⚠ truncated at render cap ({0:,}); "
                       "raise it in the controls to see more").format(self.MAX_POINTS)
               if truncated else
               (self.tr("  ·  entire local catalog")
                if n > 1_000_000 and r >= reach else "")))

        self._set_points(data)
        self._fill_table(data)
        if getattr(self, "_suppress_fit", False):
            self._suppress_fit = False
        else:
            self._fit_view()
        if self._combo_color.currentIndex() == 3:
            self._start_colour_resolve()

    def _set_points(self, data: Optional[dict]):
        if not _has_gl() or not self._gl_ready:
            return
        if getattr(self, "_asterism_active", False):
            return
        if data is None or len(data["source_id"]) == 0:
            self._scatter.setData(pos=np.zeros((0, 3), dtype=np.float32))
            self._marker.setData(pos=np.zeros((0, 3), dtype=np.float32))
            self._droplines.setData(pos=np.zeros((0, 3), dtype=np.float32))
            self._view.set_pick_points(None)
            self._table.setRowCount(0)
            self._clear_info()
            return
        self._view.set_pick_points(data["xyz"])
        self._recolor()

    def _on_color_mode_changed(self, index: int):
        if index == 3:                     # XP Spectrum (true colour)
            self._start_colour_resolve()
        else:
            self._recolor()

    def _start_colour_resolve(self):
        """Kick off spectrum -> colour resolution for the loaded stars."""
        if self._data is None or len(self._data["source_id"]) == 0:
            return
        if self._colour_worker is not None and self._colour_worker.isRunning():
            return

        sids = self._data["source_id"]
        n = len(sids)

        # Serve whatever we've already integrated, then only work on the rest.
        rgb   = np.zeros((n, 3), dtype=np.float32)
        found = np.zeros(n, dtype=bool)
        is_bright = self._data.get("is_bright")
        # Gaia stars brighter than G 4 come from the spectra bundled with
        # SASpro, with or without an installed library.
        bundled = _bundled_bright_colours(self._data_release)
        todo  = []
        for i in range(n):
            # Bright stars already carry a colour, derived at build time from
            # B-V through the same CIE integrator. Never ask Gaia for them —
            # it has no spectrum, that's the whole reason they're hardcoded.
            if is_bright is not None and is_bright[i]:
                rgb[i] = self._data["rgb"][i]
                found[i] = True
                continue
            c = self._colour_cache.get(int(sids[i]))
            if c is None and bundled:
                c = bundled.get(int(sids[i]))
            if c is not None:
                rgb[i] = c
                found[i] = True
            else:
                todo.append(i)

        if not todo:
            # Everything already coloured (all bright, and/or all cached).
            # No XP tiers needed — don't nag about installing them.
            self._spec_rgb, self._spec_found = rgb, found
            self._recolor()
            return

        # Only now do we actually need spectra. If no XP tier is installed we
        # can still colour the bright stars; the Gaia ones stay grey.
        release = self._data_release
        try:
            xp_lib = get_library()
            installed = bool(xp_lib.installed_bands())
            xp_counts = xp_lib.release_counts()
        except Exception:
            installed, xp_counts = False, {}
        if not installed:
            self._spec_rgb, self._spec_found = rgb, found
            n_bright = int(np.count_nonzero(is_bright)) if is_bright is not None else 0
            self._status.setText(
                self.tr("True colour: {0} naked-eye stars coloured from B–V. Gaia stars need XP spectra — install a tier on the Spectrum Library tab (Ultra-Bright is only ~47 MB).").format(n_bright)
            )
            self._recolor()
            return
        if release is not None and release not in xp_counts:
            # The extract's source_ids are e.g. DR4 ids and every XP tier is
            # DR3: an id lookup would miss, or worse, hit a different star.
            self._spec_rgb, self._spec_found = rgb, found
            n_bright = int(np.count_nonzero(is_bright)) if is_bright is not None else 0
            self._status.setText(
                self.tr("True colour: {0} naked-eye stars coloured from B–V. The neighborhood extract is Gaia {1} but the installed XP tiers are {2}; Gaia stars stay grey until both come from the same release.").format(
                    n_bright, release, ", ".join(sorted(xp_counts)))
            )
            self._recolor()
            return

        # Spend the budget on the brightest stars — colour reads best there,
        # and faint M dwarfs mostly have no XP spectrum anyway.
        todo = np.array(todo, dtype=np.int64)
        g = self._data["gmag"][todo]
        g = np.where(np.isfinite(g), g, 99.0)
        order = todo[np.argsort(g)][: self.MAX_SPECTRUM_STARS]

        self._spec_rgb, self._spec_found = rgb, found
        if len(todo) > len(order):
            self._status.setText(
                self.tr("Integrating XP spectra for {0:,} stars…  (capped from {1:,})")
                .format(len(order), len(todo)))
        else:
            self._status.setText(
                self.tr("Integrating XP spectra for {0:,} stars…").format(len(order)))

        self._colour_worker = _SpectrumColourWorker(sids, order,
                                                    release=release, parent=None)
        self._colour_worker.finished_colours.connect(self._on_colours_ready)
        self._colour_worker.failed.connect(self._on_colours_failed)
        self._colour_worker.start()

    def _on_colours_failed(self, msg: str):
        self._colour_worker = None
        self._status.setText(self.tr("Colour resolve failed: {0}").format(msg))

    def _on_colours_ready(self, rgb: np.ndarray, found: np.ndarray):
        self._colour_worker = None
        if self._data is None or len(rgb) != len(self._data["source_id"]):
            return   # data changed under us

        # Merge with anything already cached, then update the cache.
        if self._spec_rgb is not None and self._spec_found is not None:
            merged_found = self._spec_found | found
            merged_rgb = np.where(found[:, None], rgb, self._spec_rgb)
        else:
            merged_found, merged_rgb = found, rgb

        sids = self._data["source_id"]
        for i in np.nonzero(found)[0]:
            sid = int(sids[i])
            if sid > 0:                     # negative ids are hardcoded stars
                self._colour_cache[sid] = merged_rgb[i].copy()

        self._spec_rgb, self._spec_found = merged_rgb, merged_found

        # Report the XP-spectrum fraction over GAIA stars only. Bright stars
        # are coloured from B-V, not from a spectrum; counting them would
        # inflate the number and misrepresent Gaia's spectroscopic coverage.
        is_bright = self._data.get("is_bright")
        if is_bright is None:
            is_bright = np.zeros(len(sids), dtype=bool)
        gaia_mask = ~is_bright
        n_gaia = int(gaia_mask.sum())
        n_found = int((merged_found & gaia_mask).sum())
        n_bright = int(is_bright.sum())
        if n_gaia == 0:
            self._status.setText(
                self.tr("True colour: {0} naked-eye stars coloured from B–V (no Gaia stars loaded).").format(n_bright))
        else:
            bright_note = (self.tr(" + {0} naked-eye stars coloured from B–V.").format(n_bright)
                           if n_bright else "")
            self._status.setText(
                self.tr("True colour: {0:,}/{1:,} Gaia stars have XP spectra ({2:.0%}). Grey = no spectrum (the Gaia DR4 XP library covers G≈4–17).{3}").format(n_found, n_gaia, n_found/n_gaia, bright_note)
            )
        self._recolor()

    MAX_DROPLINE_STARS = 20_000
    MAX_TICK_LABELS    = 16
    MAX_ASTERISM_STARS = 16

    def _update_droplines(self, colors: Optional[np.ndarray] = None):
        """
        One segment per star, from (x,y,z) to (x,y,0). Faded toward the plane so
        it reads as a shadow-line rather than a stalk the star is standing on.

        Capped: 2 vertices per star, so 20k stars = 40k vertices. Beyond that
        the lines stop clarifying and start being a grey fog anyway.
        """
        if not self._gl_ready:
            return
        if (self._data is None or len(self._data["source_id"]) == 0
                or not self._chk_droplines.isChecked()):
            self._droplines.setData(pos=np.zeros((0, 3), dtype=np.float32))
            return

        xyz = self._data["xyz"]
        n = len(xyz)
        if n > self.MAX_DROPLINE_STARS:
            # Show them for the nearest stars only — that's where the depth
            # ambiguity actually matters.
            keep = np.argsort(self._data["dist_pc"])[: self.MAX_DROPLINE_STARS]
            xyz = xyz[keep]
            colors = colors[keep] if colors is not None else None
            n = len(xyz)

        pts = np.empty((2 * n, 3), dtype=np.float32)
        pts[0::2] = xyz                       # at the star
        pts[1::2] = xyz
        pts[1::2, 2] = 0.0                    # dropped to the galactic plane

        cols = np.empty((2 * n, 4), dtype=np.float32)
        if colors is not None and len(colors) == n:
            cols[0::2, :3] = colors[:, :3]
            cols[1::2, :3] = colors[:, :3]
        else:
            cols[:, :3] = 0.55
        cols[0::2, 3] = 0.33                  # opaque-ish at the star
        cols[1::2, 3] = 0.0                   # invisible at the plane

        self._droplines.setData(pos=pts, color=cols, width=1.0, antialias=True)

    def _update_axes(self):
        """
        Three galactic reference directions plus the Sun's own tilt.

        The first three are large-scale galactic geometry. The fourth — the
        Sun's rotation axis — is a different kind of thing: it's the tilt of
        our own star, not a direction anything travels. Drawn short, from the
        Sun, and labelled so nobody mistakes it for a motion vector.
        """
        if not self._gl_ready:
            return
        if not self._chk_axes.isChecked():
            self._axes.setData(pos=np.zeros((0, 3), dtype=np.float32))
            for t in self._axis_labels:
                t.setData(text="")
            return

        r = float(self._spin_radius.value())
        L = r * 1.15                       # push just past the star field
        S = r * 0.30                       # solar pole: short, it's a local cue

        sp = SOLAR_NORTH_POLE_GAL * S

        pts = np.array([
            [0, 0, 0], [L, 0, 0],         # +X -> galactic centre
            [0, 0, 0], [0, L, 0],         # +Y -> where the Sun is headed
            [0, 0, 0], [0, 0, L * 0.6],   # +Z -> north galactic pole
            [0, 0, 0], sp,                # Sun's rotation axis
        ], dtype=np.float32)

        cols = np.array([
            [1.00, 0.45, 0.40, 0.15], [1.00, 0.45, 0.40, 0.85],
            [0.45, 0.95, 0.55, 0.15], [0.45, 0.95, 0.55, 0.75],
            [0.50, 0.70, 1.00, 0.15], [0.50, 0.70, 1.00, 0.75],
            [1.00, 0.92, 0.35, 0.25], [1.00, 0.92, 0.35, 0.95],   # solar yellow
        ], dtype=np.float32)

        self._axes.setData(pos=pts, color=cols, width=2.0, antialias=True)

        labels = [
            (np.array([L * 1.02, 0, 0]), self.tr("toward Galactic Centre"), (255, 130, 115, 255)),
            (np.array([0, L * 1.02, 0]), self.tr("Sun's orbital direction"), (120, 240, 145, 255)),
            (np.array([0, 0, L * 0.62]), self.tr("Galactic North"), (130, 180, 255, 255)),
            (sp * 1.06,                  self.tr("Sun's N pole"),  (255, 230, 110, 255)),
        ]
        for item, (pos, text, col) in zip(self._axis_labels, labels):
            item.setData(pos=pos, text=text, color=col)

    def _update_tick_labels(self):
        """
        Label each grid ring with its distance from the Sun, so a tick is a
        readable number of parsecs rather than an arbitrary line.

        Ticks are placed on +X and +Y at multiples of the grid spacing set in
        _fit_view (step = r/5), which is what the grid actually draws. Both axes
        get labels because at an oblique camera angle one of them is always
        nearly edge-on and unreadable.
        """
        if not self._gl_ready or not self._tick_labels:
            return

        if not self._chk_ticks.isChecked():
            for t in self._tick_labels:
                t.setData(text="")
            return

        r = float(self._spin_radius.value())
        step = max(r / 5.0, 0.2)

        # Rings that actually fall inside the grid. Skip k=0 (that's the Sun).
        n = int(math.floor(r / step + 1e-6))
        n = max(1, n)

        # Enough decimals to distinguish adjacent ticks, but no more.
        dec = 0 if step >= 1.0 else (1 if step >= 0.1 else 2)

        slot = 0
        for k in range(1, n + 1):
            d = k * step
            if d > r * 1.001:
                break
            txt = f"{d:.{dec}f}"
            if k == n:
                txt += " pc"

            for pos in (np.array([d, 0.0, 0.0], dtype=np.float32),
                        np.array([0.0, d, 0.0], dtype=np.float32)):
                if slot >= len(self._tick_labels):
                    break
                self._tick_labels[slot].setData(
                    pos=pos, text=txt, color=(110, 125, 150, 255))
                slot += 1

        for i in range(slot, len(self._tick_labels)):
            self._tick_labels[i].setData(text="")

    def _recolor(self):
        if getattr(self, "_asterism_active", False):
            return
        if (not _has_gl() or not self._gl_ready or self._data is None
                or len(self._data["source_id"]) == 0):
            return

        idx = self._combo_color.currentIndex()
        sizes = _star_sizes(self._data["gmag"], base=self._slider_size.value() / 10.0)

        if idx == 3:
            n = len(self._data["source_id"])
            colors = np.empty((n, 4), dtype=np.float32)
            if self._spec_rgb is None or self._spec_found is None:
                colors[:] = np.array([0.45, 0.45, 0.5, 0.5], dtype=np.float32)
            else:
                # Stars with a spectrum: their true colour, opaque.
                colors[:, :3] = self._spec_rgb
                colors[:, 3] = 0.95
                # Stars without: dim neutral grey. Not a guess dressed up as
                # data — you can see exactly which stars Gaia characterised.
                miss = ~self._spec_found
                colors[miss] = np.array([0.42, 0.42, 0.48, 0.35], dtype=np.float32)
        else:
            mode = {0: "absmag", 1: "appmag", 2: "dist"}[idx]
            colors = _star_colors(self._data["gmag"], self._data["dist_pc"], mode)

        self._scatter.setData(pos=self._data["xyz"], color=colors, size=sizes,
                              pxMode=True)
        self._update_droplines(colors)

    def _fit_view(self):
        if not _has_gl() or not self._gl_ready:
            return
        if getattr(self, "_asterism_active", False):
            self._frame_asterism()
            return
        r = float(self._spin_radius.value())
        self._view.setCameraPosition(distance=max(r * 3.0, 2.0))
        try:
            self._grid.setSize(x=2 * r, y=2 * r, z=1)
            step = max(r / 5.0, 0.2)
            self._grid.setSpacing(x=step, y=step, z=step)
        except Exception:
            pass
        self._update_axes()
        self._update_tick_labels()

    def _reset_view(self):
        """Sun-centered, default angles, zoom fit to the current radius."""
        if not _has_gl() or not self._gl_ready:
            return
        if getattr(self, "_asterism_active", False):
            self._frame_asterism()
            return
        from pyqtgraph import Vector
        r = float(self._spin_radius.value())
        # opts["center"] is what Ctrl+drag panning moves; reset it explicitly.
        try:
            self._view.opts["center"] = Vector(0, 0, 0)
        except Exception:
            pass
        # pyqtgraph's defaults: azimuth 45°, elevation 30°. These match the
        # camera pyqtgraph installs on GLViewWidget construction, so a
        # fresh-from-open view and a post-reset view look identical.
        self._view.setCameraPosition(
            pos=Vector(0, 0, 0),
            distance=max(r * 3.0, 2.0),
            azimuth=45.0,
            elevation=30.0,
        )
        try:
            self._grid.setSize(x=2 * r, y=2 * r, z=1)
            step = max(r / 5.0, 0.2)
            self._grid.setSpacing(x=step, y=step, z=step)
        except Exception:
            pass
        self._update_axes()
        self._update_tick_labels()
        self._view.update()

    # ── asterisms ─────────────────────────────────────────────────────────

    def _asterism_arrays(self, name: str):
        """(xyz float32 (N,3), names list, lines list) for an asterism, cached.
        RA/Dec/dist -> galactic cartesian via astropy, matching the frame the
        Gaia extract and bright-star table already use."""
        cache = self._aster_cache
        if name in cache:
            return cache[name]
        entry = ASTERISMS.get(name)
        if entry is None:
            return None
        stars = entry["stars"]
        try:
            import astropy.units as u
            from astropy.coordinates import SkyCoord
        except Exception as e:
            self._status.setText(self.tr("astropy required for asterisms: {0}").format(e))
            return None
        ra   = np.array([s[1] for s in stars], dtype=np.float64)
        dec  = np.array([s[2] for s in stars], dtype=np.float64)
        dist = np.array([s[3] for s in stars], dtype=np.float64)
        cart = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, distance=dist * u.pc,
                        frame="icrs").galactic.cartesian
        xyz = np.empty((len(stars), 3), dtype=np.float32)
        xyz[:, 0] = cart.x.to_value(u.pc)
        xyz[:, 1] = cart.y.to_value(u.pc)
        xyz[:, 2] = cart.z.to_value(u.pc)
        res = (xyz, [s[0] for s in stars], entry["lines"])
        cache[name] = res
        return res

    def _on_asterism_changed(self, index: int):
        name = self._combo_asterism.itemText(index)
        if index <= 0:                     # "— none —"
            self._clear_asterism()
            self._btn_earth_view.setEnabled(False)
            return
        self._load_asterism(name)
        self._btn_earth_view.setEnabled(True)

    def _load_asterism(self, name: str):
        if not _has_gl() or not self._gl_ready:
            return
        res = self._asterism_arrays(name)
        if res is None:
            return
        xyz, names, lines = res
        self._aster_xyz = xyz
        self._asterism_active = True

        # Hide the Gaia layer — the constellation is the whole show. Keep the
        # Sun marker at the origin as a reference; drop everything else.
        self._scatter.setData(pos=np.zeros((0, 3), dtype=np.float32))
        self._droplines.setData(pos=np.zeros((0, 3), dtype=np.float32))
        self._marker.setData(pos=np.zeros((0, 3), dtype=np.float32))
        self._axes.setData(pos=np.zeros((0, 3), dtype=np.float32))
        for t in self._axis_labels:
            t.setData(text="")
        for t in self._tick_labels:
            t.setData(text="")
        self._view.set_pick_points(None)
        self._clear_info()
        self._table.setRowCount(0)

        # Stars
        self._aster_scatter.setData(
            pos=xyz,
            color=np.tile(np.array([1.0, 0.95, 0.80, 1.0], dtype=np.float32),
                          (len(xyz), 1)),
            size=np.full(len(xyz), 10.0, dtype=np.float32), pxMode=True)

        # Connecting lines
        if lines:
            seg = np.empty((2 * len(lines), 3), dtype=np.float32)
            for k, (i, j) in enumerate(lines):
                seg[2 * k]     = xyz[i]
                seg[2 * k + 1] = xyz[j]
            self._aster_lines.setData(pos=seg, color=(0.45, 0.85, 1.0, 0.75),
                                      width=2.0, antialias=True, mode="lines")
        else:
            self._aster_lines.setData(pos=np.zeros((0, 3), dtype=np.float32))

        # Labels
        for idx, lbl in enumerate(self._aster_labels):
            if idx < len(names):
                lbl.setData(pos=xyz[idx], text=names[idx], color=(220, 230, 255, 255))
            else:
                lbl.setData(text="")

        self._frame_asterism()

        dists = [s[3] for s in ASTERISMS[name]["stars"]]
        self._status.setText(
            self.tr("{0}: {1} stars spanning {2:.0f}–{3:.0f} pc in depth. The flat shape you know is a line-of-sight illusion — click “Earth View” to flatten it, then drag to orbit and watch the stars pull apart. (Bright naked-eye stars, hardcoded — not from Gaia.)").format(name, len(xyz), min(dists), max(dists)))

    def _clear_asterism(self):
        self._asterism_active = False
        self._aster_xyz = None
        if _has_gl() and self._gl_ready:
            self._aster_scatter.setData(pos=np.zeros((0, 3), dtype=np.float32))
            self._aster_lines.setData(pos=np.zeros((0, 3), dtype=np.float32))
            for lbl in self._aster_labels:
                lbl.setData(text="")
        # Restore the Gaia layer and recenter on the Sun. Asterism framing left
        # opts['center'] out at the constellation centroid, so a plain _fit_view
        # would look at empty space (black screen) — _reset_view puts the center
        # back at the origin.
        if self._data is not None:
            self._recolor()
            self._reset_view()
        else:
            self._reload()
            self._reset_view()

    def _open_wedge_dialog(self):
        if self._data is None or self._selected_idx is None:
            return
        idx = self._selected_idx
        x, y, z = (float(v) for v in self._data["xyz"][idx])
        r = math.sqrt(x * x + y * y + z * z)
        if r < 1e-9:
            self._status.setText(self.tr("Can't wedge on the Sun — pick a star."))
            return
        l0 = math.degrees(math.atan2(y, x)) % 360.0
        b0 = math.degrees(math.asin(max(-1.0, min(1.0, z / r))))
        if self._selected_is_bright():
            name = str(self._data["name"][idx])
        else:
            name = (f"Gaia {self._data_release or 'DR3'} "
                    f"{int(self._data['source_id'][idx])}")
        dl_init = self._wedge[2] if self._wedge else 20.0
        db_init = self._wedge[3] if self._wedge else 15.0
        dlg = _WedgeDialog(name, l0, b0, dl_init, db_init, parent=self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        self._apply_wedge(l0, b0, dlg.plane_half(), dlg.ns_half())

    def _apply_wedge(self, l0: float, b0: float, half_l: float, half_b: float):
        self._wedge = (l0, b0, half_l, half_b)
        self._wedge_active = True
        self._btn_clear_wedge.setEnabled(True)
        self._suppress_fit = True     # keep the viewpoint you sliced from
        self._reload()

    def _clear_wedge(self):
        if not self._wedge_active:
            return
        self._wedge_active = False
        self._wedge = None
        self._btn_clear_wedge.setEnabled(False)
        self._reload()

    def _frame_asterism(self):
        """Angled 3/4 view that frames the whole asterism — depth visible at a
        glance. Also grows the galactic grid to reach out under the stars."""
        if not _has_gl() or not self._gl_ready or self._aster_xyz is None:
            return
        from pyqtgraph import Vector
        xyz = self._aster_xyz
        c = xyz.mean(axis=0)
        spread = (float(np.linalg.norm(xyz - c, axis=1).max())
                  if len(xyz) > 1 else 50.0)
        try:
            reach = float(np.linalg.norm(c)) + spread
            self._grid.setSize(x=2 * reach, y=2 * reach, z=1)
            self._grid.setSpacing(x=reach / 6.0, y=reach / 6.0, z=reach / 6.0)
        except Exception:
            pass
        self._view.setCameraPosition(pos=Vector(*c), distance=max(spread * 2.6, 5.0),
                                     azimuth=45.0, elevation=25.0)

    def _asterism_earth_view(self):
        """Camera at the Sun looking toward the asterism centroid: the 3D lines
        collapse into the familiar Earth-sky projection."""
        if not self._asterism_active or self._aster_xyz is None:
            return
        from pyqtgraph import Vector
        c = self._aster_xyz.mean(axis=0)
        r = float(np.linalg.norm(c))
        if r < 1e-6:
            return
        az = math.degrees(math.atan2(-c[1], -c[0]))
        el = math.degrees(math.asin(max(-1.0, min(1.0, -c[2] / r))))
        self._view.setCameraPosition(pos=Vector(*c), distance=r,
                                     azimuth=az, elevation=el)
        self._status.setText(
            self.tr("Earth View — camera at the Sun. The lines now match the flat pattern "
            "you see in the night sky. Drag to orbit and watch the stars separate "
            "in depth."))

    # ── table + selection ─────────────────────────────────────────────────

    def _fill_table(self, data: dict):
        n = min(len(data["source_id"]), self.TABLE_ROWS)
        self._table.setRowCount(n)
        ib = data.get("is_bright")
        for i in range(n):
            g = data["gmag"][i]
            r = data["ruwe"][i]
            bright = ib is not None and ib[i]
            label = str(data["name"][i]) if bright else f"{i + 1}"
            vals = [
                label,
                f"{data['dist_pc'][i]:.3f}",
                "—" if not np.isfinite(g) else f"{g:.2f}",
                "—" if not np.isfinite(r) else f"{r:.2f}",
            ]
            for c, v in enumerate(vals):
                item = QTableWidgetItem(v)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if bright:
                    item.setForeground(QColor("#ffd966"))
                    item.setToolTip(self.tr("Naked-eye star — too bright for Gaia (saturates below G≈3)"))
                self._table.setItem(i, c, item)
        self._table.resizeColumnsToContents()

    def _on_table_select(self):
        rows = self._table.selectionModel().selectedRows()
        if not rows:
            return
        self._select_index(rows[0].row(), scroll_table=False)

    def _on_point_picked(self, idx: int):
        self._select_index(idx, scroll_table=True)

    def _on_point_right_clicked(self, idx: int, global_pos):
        """Right-click a star in the 3D view: select it, then offer actions."""
        self._select_index(idx, scroll_table=True)
        self._show_star_menu(global_pos)

    def _spectrum_availability(self, sid: int) -> Tuple[bool, str]:
        """
        (available, reason). Cheap: get_spectrum/has_spectrum are primary-key
        lookups on source_id — no spatial search, no scan.
        """
        if self._selected_is_bright():
            return False, ("Too bright for Gaia — saturates below G≈3, which is "
                           "exactly why this star is hardcoded")
        release = self._data_release
        try:
            # G < 4: bundled with SASpro, installed library or not
            if release is not None and get_bright_xp().has_spectrum(sid, release=release):
                return True, ""
        except Exception:
            pass
        try:
            lib = get_library()
        except Exception as e:
            return False, f"Spectral library unavailable ({e})"

        if not lib.installed_bands():
            return False, "No XP spectral tiers installed (Spectrum Library tab)"
        if release is not None and release not in lib.release_counts():
            return False, (f"The neighborhood extract is Gaia {release}; no XP "
                           f"tier of that release is installed")
        try:
            if lib.has_spectrum(sid, release=release):
                return True, ""
        except Exception as e:
            return False, f"Lookup failed ({e})"

        # The XP library covers G 4–17 (DR4; DR3 2.2–15). Most stars in a 300 pc
        # neighbourhood are faint M dwarfs well past that limit, so "no
        # spectrum" is the common, expected case — say so rather than
        # implying something is broken.
        g = float("nan")
        if self._data is not None and self._selected_idx is not None:
            g = float(self._data["gmag"][self._selected_idx])
        if np.isfinite(g) and g >= 17.0:
            return False, f"No XP spectrum — G={g:.2f} is past the XP library's G 17 limit"
        if np.isfinite(g) and g < 4.0:
            bundled_rel = get_bright_xp().release()
            if bundled_rel and release != bundled_rel:
                return False, (f"No XP spectrum — SASpro's spectra of stars brighter than "
                               f"G 4 are Gaia {bundled_rel}, and this extract is Gaia {release}")
            return False, (f"No XP spectrum — G={g:.2f} saturates Gaia's detectors, and "
                           f"Gaia published no XP spectrum for this star")
        return False, "Not present in the installed XP tiers"

    def _show_star_menu(self, global_pos):
        sid = self._selected_sid()
        if sid is None:
            return

        menu = QMenu(self)

        # Always enabled for Gaia sources — the popup reports a miss far more
        # usefully than a greyed-out item, and this saves a PK lookup across
        # every open XP connection on every right-click. Bright stars are the
        # one genuine exception: Gaia saturates on them, so no XP spectrum
        # exists by construction.
        is_bright = self._selected_is_bright()
        act_spec = menu.addAction(self.tr("View XP Spectrum"))
        act_spec.setEnabled(not is_bright)
        if is_bright:
            act_spec.setToolTip(
                self.tr("Too bright for Gaia — saturates below G≈3, which is exactly "
                "why this star is hardcoded"))

        menu.addSeparator()
        act_simbad = menu.addAction(self.tr("Resolve in SIMBAD"))
        act_web    = menu.addAction(self.tr("Open in SIMBAD (browser)"))
        menu.addSeparator()
        act_wedge = menu.addAction(self.tr("Wedge slice from here…"))
        act_wedge_clear = menu.addAction(self.tr("Clear wedge slice")) if self._wedge_active else None
        menu.addSeparator()
        act_copy = menu.addAction(
            self.tr("Copy name") if self._selected_is_bright() else self.tr("Copy source_id"))

        # Menus don't show disabled-item tooltips by default.
        menu.setToolTipsVisible(True)

        chosen = menu.exec(global_pos)
        if chosen is None:
            return
        if chosen is act_spec:
            self.spectrumRequested.emit(int(sid))
        elif chosen is act_simbad:
            self._resolve_simbad()
        elif chosen is act_web:
            self._open_simbad_web()
        elif chosen is act_wedge:
            self._open_wedge_dialog()
        elif act_wedge_clear is not None and chosen is act_wedge_clear:
            self._clear_wedge()
        elif chosen is act_copy:
            txt = (str(self._data["name"][self._selected_idx])
                   if self._selected_is_bright() else str(sid))
            QApplication.clipboard().setText(txt)
            self._status.setText(self.tr("Copied “{0}” to clipboard.").format(txt))

    def _on_table_context_menu(self, pos):
        """Right-click a row in the nearest-star table -> same menu."""
        item = self._table.itemAt(pos)
        if item is None:
            return
        self._select_index(item.row(), scroll_table=False)
        self._show_star_menu(self._table.viewport().mapToGlobal(pos))

    def _select_index(self, idx: int, scroll_table: bool):
        if self._data is None or idx < 0 or idx >= len(self._data["source_id"]):
            return
        self._selected_idx = idx

        if _has_gl() and self._gl_ready:
            self._marker.setData(pos=self._data["xyz"][idx:idx + 1],
                                 color=np.array([[0.35, 1.0, 1.0, 1.0]], dtype=np.float32),
                                 size=np.array([18.0], dtype=np.float32), pxMode=True)

        if scroll_table:
            if idx < self._table.rowCount():
                self._table.blockSignals(True)
                self._table.selectRow(idx)
                self._table.scrollToItem(self._table.item(idx, 0),
                                         QTableWidget.ScrollHint.PositionAtCenter)
                self._table.blockSignals(False)
            else:
                # The table only lists the nearest TABLE_ROWS stars. A star
                # picked from the 3D view can legitimately lie beyond that, so
                # clear the stale highlight rather than leaving a wrong row lit.
                self._table.blockSignals(True)
                self._table.clearSelection()
                self._table.blockSignals(False)

        sid  = int(self._data["source_id"][idx])
        d    = float(self._data["dist_pc"][idx])
        g    = float(self._data["gmag"][idx])
        ruwe = float(self._data["ruwe"][idx])
        x, y, z = (float(v) for v in self._data["xyz"][idx])
        ra   = float(self._data["ra"][idx])
        dec  = float(self._data["dec"][idx])
        ly = d * 3.26156

        ib = self._data.get("is_bright")
        if ib is not None and ib[idx]:
            name = self._data["name"][idx]
            simbad_id = self._data["simbad_id"][idx] or "—"
            sp = self._data["sp_type"][idx] or "—"
            teff = float(self._data["teff"][idx])
            plx_ok = bool(self._data["plx_ok"][idx])

            warn = ("" if plx_ok else
                    self.tr("\n⚠ weak parallax (SNR<5) — distance is indicative only"))
            self._info.setPlainText(
                self.tr("{0}    [not in Gaia — saturates below G≈3]\n"
                        "SIMBAD  {1}    type {2}\n"
                        "dist  {3:.4f} pc   ({4:.3f} ly)\n"
                        "V {5:.2f}").format(name, simbad_id, sp, d, ly, g)
                + (self.tr("   T_eff≈{0:.0f} K (from B–V)").format(teff) if teff else "")
                + self.tr("\nRA {0:.6f}°   Dec {1:.6f}°\n"
                          "galactic XYZ  ({2:.3f}, {3:.3f}, {4:.3f}) pc").format(ra, dec, x, y, z)
                + warn
            )
        else:
            absg = (g - 5.0 * math.log10(max(d, 1e-6)) + 5.0) if np.isfinite(g) else float("nan")
            self._info.setPlainText(
                self.tr("Gaia {11} {0}\n"
                        "dist  {1:.4f} pc   ({2:.3f} ly)\n"
                        "G {3}   M_G {4}   RUWE {5}\n"
                        "RA {6:.6f}°   Dec {7:.6f}°\n"
                        "galactic XYZ  ({8:.3f}, {9:.3f}, {10:.3f}) pc").format(
                    sid, d, ly,
                    '—' if not np.isfinite(g) else f'{g:.3f}',
                    '—' if not np.isfinite(absg) else f'{absg:.3f}',
                    '—' if not np.isfinite(ruwe) else f'{ruwe:.3f}',
                    ra, dec, x, y, z, self._data_release or "DR3")
            )
        self._btn_simbad.setEnabled(True)
        self._btn_simbad_web.setEnabled(True)

    def _clear_info(self):
        self._info.clear()
        self._selected_idx = None
        self._btn_simbad.setEnabled(False)
        self._btn_simbad_web.setEnabled(False)

    # ── SIMBAD ────────────────────────────────────────────────────────────

    def _selected_sid(self) -> Optional[int]:
        if self._data is None or self._selected_idx is None:
            return None
        return int(self._data["source_id"][self._selected_idx])

    def data_release(self) -> Optional[str]:
        """Gaia release the loaded source_ids belong to (None: none loaded)."""
        return self._data_release

    def _selected_is_bright(self) -> bool:
        if self._data is None or self._selected_idx is None:
            return False
        ib = self._data.get("is_bright")
        return bool(ib is not None and ib[self._selected_idx])

    def _selected_identifier(self) -> Optional[str]:
        """SIMBAD identifier: the star's name if hardcoded, else its Gaia id
        under the extract's own release ('Gaia DR3 …' / 'Gaia DR4 …')."""
        if self._data is None or self._selected_idx is None:
            return None
        if self._selected_is_bright():
            sid = self._data["simbad_id"][self._selected_idx]
            nm  = self._data["name"][self._selected_idx]
            return str(sid) if sid else str(nm)
        return f"Gaia {self._data_release or 'DR3'} {self._selected_sid()}"

    @staticmethod
    def _simbad_row_ids(res, j: int) -> Tuple[str, str]:
        """(main_id, otype) from a SIMBAD result row, across astroquery versions."""
        cols = {c.upper(): c for c in res.colnames}
        main  = str(res[cols["MAIN_ID"]][j]) if "MAIN_ID" in cols else "?"
        otype = str(res[cols["OTYPE"]][j])   if "OTYPE"   in cols else ""
        return main.strip(), otype.strip()

    @staticmethod
    def _nearest_simbad_row(res, ra: float, dec: float):
        """
        (row_index, separation_arcsec) of the SIMBAD row closest to (ra, dec).

        astroquery >= 0.4.8 returns 'ra'/'dec' as float degrees. Older versions
        return 'RA'/'DEC' as sexagesimal strings. Parse whichever we get.
        """
        import astropy.units as u
        from astropy.coordinates import SkyCoord

        cols = {c.upper(): c for c in res.colnames}
        if "RA" not in cols or "DEC" not in cols:
            return None, 0.0

        ra_col, dec_col = cols["RA"], cols["DEC"]
        try:
            sky = SkyCoord(res[ra_col], res[dec_col], unit=(u.deg, u.deg))
        except Exception:
            try:
                sky = SkyCoord(res[ra_col], res[dec_col],
                               unit=(u.hourangle, u.deg))   # sexagesimal
            except Exception:
                return None, 0.0

        target = SkyCoord(ra=ra * u.deg, dec=dec * u.deg)
        seps = target.separation(sky).arcsec
        j = int(np.argmin(seps))
        return j, float(seps[j])

    def _resolve_simbad(self):
        # Bright stars have a real identifier; use it directly.
        if self._selected_is_bright():
            ident = self._selected_identifier()
            if ident is None:
                return
            self._status.setText(self.tr("Resolving {0} via SIMBAD…").format(ident))
            QApplication.processEvents()
            try:
                from setiastro.saspro import cds_health
                # A bare Simbad() goes to Strasbourg whatever mirror is up.
                s = cds_health.simbad_client()
                try:
                    s.add_votable_fields("otype")
                except Exception:
                    pass
                res = s.query_object(ident)
                if res is None or len(res) == 0:
                    self._status.setText(self.tr("SIMBAD has no entry for {0}.").format(ident))
                    return
                main, otype = self._simbad_row_ids(res, 0)
                self._info.setPlainText(
                    self._info.toPlainText()
                    + f"\nSIMBAD: {main}" + (f"   ({otype})" if otype else ""))
                self._status.setText(f"SIMBAD: {main}")
            except Exception as e:
                self._status.setText(self.tr("SIMBAD lookup failed: {0}").format(e))
            return

        # Gaia stars: cone search. `Gaia DR3 <id>` only resolves for the subset
        # SIMBAD has cross-matched — most of a 300 pc neighborhood is faint M
        # dwarfs it has never catalogued, so query_object returns nothing.
        if self._data is None or self._selected_idx is None:
            return
        i = self._selected_idx
        ra  = float(self._data["ra"][i])
        dec = float(self._data["dec"][i])
        sid = int(self._data["source_id"][i])

        rel = self._data_release or "DR3"
        self._status.setText(self.tr("Cone-searching SIMBAD near Gaia {1} {0}…").format(sid, rel))
        QApplication.processEvents()

        try:
            from setiastro.saspro import cds_health
            from astropy.coordinates import SkyCoord
            import astropy.units as u

            s = cds_health.simbad_client()
            try:
                s.add_votable_fields("otype")
            except Exception:
                pass

            coord = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")

            # Gaia positions are J2016.0 (DR3) / J2017.5 (DR4); SIMBAD serves J2000.0. A high-PM star
            # can sit well outside 10". Widen rather than declare "not found".
            res = None
            used_r = 0.0
            for r_as in (20.0, 60.0):
                try:
                    res = s.query_region(coord, radius=r_as * u.arcsec)
                except Exception:
                    res = None
                if res is not None and len(res) > 0:
                    used_r = r_as
                    break

            if res is None or len(res) == 0:
                self._status.setText(
                    self.tr("No SIMBAD object within 60\" of Gaia {1} {0}. Most faint neighborhood dwarfs are not in SIMBAD.").format(sid, rel))
                return

            j, sep = self._nearest_simbad_row(res, ra, dec)
            if j is None:
                self._status.setText(self.tr("SIMBAD returned rows with unusable coordinates."))
                return

            main, otype = self._simbad_row_ids(res, j)
            n_hits = len(res)

            extra = f"\nSIMBAD: {main}" + (f"   ({otype})" if otype else "")
            extra += self.tr("\n  cone match, sep={0:.2f}\"").format(sep)
            if n_hits > 1:
                extra += self.tr("  ({0} objects in {1:.0f}\" — nearest shown)").format(n_hits, used_r)
            if sep > 20.0:
                extra += self.tr("\n  ⚠ large separation — likely proper motion (J2016 vs J2000), verify")

            self._info.setPlainText(self._info.toPlainText() + extra)
            self._status.setText(self.tr("SIMBAD: {0}  (sep {1:.2f}\")").format(main, sep))

        except Exception as e:
            self._status.setText(self.tr("SIMBAD cone search failed: {0}").format(e))

    def _open_simbad_web(self):
        from PyQt6.QtGui import QDesktopServices
        from PyQt6.QtCore import QUrl
        from urllib.parse import quote_plus
        from setiastro.saspro import cds_health

        if self._selected_is_bright():
            ident = self._selected_identifier()
            if ident is None:
                return
            url = cds_health.simbad_web_url("sim-id?Ident=" + quote_plus(ident))
        else:
            # sim-id on a Gaia DR3 id 404s for uncatalogued sources; sim-coo
            # always lands on something useful.
            if self._data is None or self._selected_idx is None:
                return
            i = self._selected_idx
            ra  = float(self._data["ra"][i])
            dec = float(self._data["dec"][i])
            url = cds_health.simbad_web_url(
                "sim-coo"
                f"?Coord={ra:.6f}+{dec:+.6f}"
                "&CooFrame=ICRS&CooEpoch=2000&CooEqui=2000"
                "&Radius=10&Radius.unit=arcsec")

        QDesktopServices.openUrl(QUrl(url))

    # ── lifecycle ─────────────────────────────────────────────────────────

    def library_changed(self):
        """
        Called when the astrometric library dir / installed files change.
        If the GL view hasn't been built yet (tab never visited), this is a
        no-op — showEvent will do the first load when the tab is opened.
        """
        refresh_neighborhood_library()
        if _has_gl() and self._gl_ready:
            # Force a reload: installing/removing the extract changes what
            # _reload() will produce, even at an unchanged radius.
            self._data = None
            self._reload()

    def shutdown(self):
        for w in (self._worker, self._colour_worker):
            if w is not None and w.isRunning():
                try:
                    w.cancel()
                except Exception:
                    pass
                w.wait(2000)
        self._worker = None
        self._colour_worker = None

class SpectrumPopupDialog(QDialog):
    """
    Non-modal single-spectrum window. Opened by right-clicking a star in the
    Neighborhood Explorer, so the 3D view stays put and several spectra can be
    compared side by side.
    """

    def __init__(self, source_id: int, parent=None,
                 release: Optional[str] = None):
        super().__init__(parent)
        sid = int(source_id)
        # Release the id belongs to (the neighborhood extract's). Lookups are
        # pinned to it; None searches every installed file, as before.
        self._release = release
        self._rel_label = release or "DR3"

        self.setWindowTitle(self.tr("XP Spectrum — Gaia {0} {1}").format(self._rel_label, sid))
        self.setWindowFlag(Qt.WindowType.Window, True)
        import platform
        if platform.system() == "Darwin":
            self.setWindowFlag(Qt.WindowType.Tool, True)
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setModal(False)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.resize(720, 460)
        self.setStyleSheet("QDialog { background:#0d0d1a; color:#ddd; }"
                           "QLabel { color:#ccc; }"
                           "QPushButton { background:#1a1a2e; color:#ccc;"
                           " border:1px solid #334; border-radius:4px; padding:5px 12px; }"
                           "QPushButton:hover { background:#222240; }")

        v = QVBoxLayout(self)
        v.setContentsMargins(12, 12, 12, 12)
        v.setSpacing(8)

        self._viewer = SpectrumViewerWidget()
        v.addWidget(self._viewer, stretch=1)

        self._info = QTextEdit()
        self._info.setReadOnly(True)
        self._info.setMaximumHeight(72)
        self._info.setStyleSheet(
            "background:#0a0a18; color:#99aacc; border:1px solid #2a2a3e; "
            "font-size:11px; font-family:monospace;")
        v.addWidget(self._info)

        row = QHBoxLayout()
        self._status = QLabel("")
        self._status.setStyleSheet("color:#668; font-size:11px;")
        self._status.setWordWrap(True)
        row.addWidget(self._status, stretch=1)
        btn_copy = QPushButton(self.tr("Copy source_id"))
        btn_copy.clicked.connect(
            lambda: QApplication.clipboard().setText(str(sid)))
        row.addWidget(btn_copy)
        btn_close = QPushButton(self.tr("Close"))
        btn_close.clicked.connect(self.close)
        row.addWidget(btn_close)
        v.addLayout(row)

        self._load(sid)

    def _load(self, sid: int):
        spec = get_spectrum_any(sid, release=self._release)
        if spec is None:
            self._viewer.clear()
            self._info.setPlainText(f"source_id: {sid}")
            try:
                xp_counts = get_library().release_counts()
            except Exception:
                xp_counts = {}
            if self._release and xp_counts and self._release not in xp_counts:
                # e.g. a DR4 explorer star while the XP tiers are still DR3
                self._status.setText(
                    self.tr("This star's id is from Gaia {0}, but the installed XP spectra are "
                            "{1}. Its spectrum can only come from a Gaia {0} XP library.").format(
                        self._release, ", ".join(sorted(xp_counts))))
                return
            self._status.setText(
                self.tr("No XP spectrum for this star in Gaia {0}. The XP library covers "
                "G ≈ 4–17 (DR3: 2.2–15); most neighborhood dwarfs are fainter.").format(self._rel_label))
            return

        info = None
        try:
            info = get_display_library().get_source_info(sid, release=self._release)
        except Exception:
            pass

        if info:
            title = f"Gaia {self._rel_label} {sid}   (G={info['gmag']:.2f})"
            self._info.setPlainText(
                f"source_id: {sid}\n"
                f"RA: {info['ra']:.6f}°    Dec: {info['dec']:.6f}°    "
                f"G mag: {info['gmag']:.3f}")
        else:
            title = f"Gaia {self._rel_label} {sid}"
            self._info.setPlainText(f"source_id: {sid}")

        self._viewer.show_spectrum(spec, title=title)
        try:
            local = get_display_library().has_spectrum(sid, release=self._release)
        except Exception:
            local = False
        self._status.setText(
            self.tr("Loaded from local library.") if local else self.tr("Loaded from live cache."))
        
# ══════════════════════════════════════════════════════════════════════════════
#  Main dialog
# ══════════════════════════════════════════════════════════════════════════════

def _stop_workers(worker_dicts) -> None:
    """Cancel and wait for a Gaia dialog's downloads (its destroyed hook)."""
    for d in worker_dicts:
        for worker in list(d.values()):
            try:
                worker.cancel()
                worker.wait()
            except Exception:
                pass


class GaiaDatabaseDialog(QDialog):
    library_changed = _Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Gaia Local Library"))
        self.setWindowFlag(Qt.WindowType.Window, True)
        self.setWindowFlag(Qt.WindowType.WindowMinimizeButtonHint, True)
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self.setMinimumSize(800, 480)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)

        self._library       = get_library()
        self._astro_library = get_astro_library()

        self._workers:       Dict[str, _GroupDownloadWorker] = {}
        self._rows:          Dict[str, _GroupRowWidget]      = {}
        self._astro_workers: Dict[str, _GroupDownloadWorker] = {}
        self._astro_rows:    Dict[str, _GroupRowWidget]      = {}
        # Last progress per running download, so a row rebuilt mid-download
        # (_refresh_groups) shows it again at once.
        self._last_progress: Dict[Tuple[str, str], Dict[str, tuple]] = {}
        # Deleted without a close -- its parent window went first, which sends
        # no closeEvent and no reject, so _shutdown never ran: stop the
        # downloads the same way. Their finish handlers then only tidy up
        # (sip.isdeleted(self)). Nothing in here may touch self.
        _ws = (self._workers, self._astro_workers)
        self.destroyed.connect(lambda _=None, ws=_ws: _stop_workers(ws))
        self._neighborhood_tab = None
        self._quad_tab = None
        self._spectrum_popups: List[SpectrumPopupDialog] = []

        self._build_ui()
        self._refresh_groups("spectral")
        self._refresh_groups("astro")

        # Size AFTER the layout exists — resize() before _build_ui() is discarded
        # when the layout is installed and Qt re-derives from sizeHint().
        try:
            avail = self.screen().availableGeometry()
            self.resize(min(1180, int(avail.width()  * 0.88)),
                        min(840,  int(avail.height() * 0.84)))
        except Exception:
            self.resize(1000, 680)

        geom = QSettings("SetiAstro", "SASpro").value("GaiaDatabaseDialog/geometry")
        if geom is not None:
            try: self.restoreGeometry(geom)
            except Exception: pass

        # NOTE: the GL view is deliberately NOT built here. Creating a
        # QOpenGLWidget inside a visible window makes Qt destroy and recreate
        # that window's native handle. We let that happen to *this dialog*, on
        # first visit to the Neighborhood Explorer tab (see its showEvent), and
        # not to the SASpro main window. Building it here instead — while the
        # dialog is still hidden — hides the flicker but pushes the rebuild up
        # to the main window, which is much worse. A blinking dialog beats a
        # blinking main window.

    # ── per-kind context helpers ───────────────────────────────────────────

    def _group_defs(self, kind: str) -> List[GroupDef]:
        return GROUP_DEFS if kind == "spectral" else ASTRO_GROUP_DEFS

    def _legacy_defs(self, kind: str) -> List[GroupDef]:
        """Groups SASpro no longer offers; listed only while their files are here."""
        return [] if kind == "spectral" else LEGACY_ASTRO_GROUP_DEFS

    def _find_group(self, kind: str, key: str) -> GroupDef:
        return next(g for g in self._group_defs(kind) + self._legacy_defs(kind) if g.key == key)

    def _outdated_files(self, kind: str, g: GroupDef, installed: List[str]) -> List[Tuple[str, str]]:
        """(file, release) for the installed files of `g` from an older Gaia
        release than the one it offers. A file whose newer version is already
        downloaded and waiting to swap in (<name>.new) is not counted."""
        if g.legacy:
            return []
        lib_dir = self._lib_dir(kind)
        try:
            lib = self._library_obj(kind)
        except Exception:
            lib = None
        out = []
        for f in installed:
            if _update_path(lib_dir / f).exists():
                continue
            rel = None
            if lib is not None:
                try:
                    rel = lib.release_of(f)
                except Exception:
                    rel = None
            rel = rel or _file_release(lib_dir / f)
            if _release_older(rel, g.release):
                out.append((f, rel))
        return out

    def _swap_in_update(self, fname: str, kind: str) -> bool:
        """
        Put a finished Update download (<fname>.new) in place of the installed
        file. SASpro's own handles on it are closed first; if something else
        still holds it, the swap happens at the next library open
        (_apply_pending_updates) and the file is remembered for the summary.
        """
        lib_dir = self._lib_dir(kind)
        new = _update_path(lib_dir / fname)
        if not new.exists():
            return True
        try:
            self._library_obj(kind).close_file(fname)
        except Exception:
            pass
        if kind != "spectral":
            try:
                get_neighborhood_library().close()    # it opens the tiers too
            except Exception:
                pass
        try:
            os.replace(new, lib_dir / fname)
            print(f"[GaiaLibrary] updated {fname}")
            return True
        except OSError as e:
            print(f"[GaiaLibrary] {fname}: update pending, file in use ({e})")
            pending = getattr(self, "_pending_updates", None)
            if pending is None:
                pending = self._pending_updates = {}
            pending.setdefault(kind, set()).add(fname)
            return False

    def _download_base(self, kind: str) -> str:
        """The preferred address (Cloudflare), for links a user opens."""
        return self._download_bases(kind)[0]

    def _download_bases(self, kind: str) -> Tuple[str, ...]:
        return LIBRARY_DOWNLOAD_BASES if kind == "spectral" else ASTRO_LIBRARY_DOWNLOAD_BASES

    def _lib_dir(self, kind: str) -> Path:
        return get_library_dir() if kind == "spectral" else get_astro_library_dir()

    def _set_lib_dir(self, kind: str, path: Path):
        if kind == "spectral":
            set_library_dir(path)
        else:
            set_astro_library_dir(path)

    def _library_obj(self, kind: str):
        return self._library if kind == "spectral" else self._astro_library

    def _refresh_library_obj(self, kind: str):
        if kind == "spectral":
            refresh_library()
            self._library = get_library()
        else:
            refresh_astro_library()
            self._astro_library = get_astro_library()
            # The neighborhood extract lives in the same directory, so any
            # install/remove/relocate on the Astrometry tab can invalidate it.
            refresh_neighborhood_library()
            tab = getattr(self, "_neighborhood_tab", None)
            if tab is not None and not sip.isdeleted(tab):
                try:
                    tab.library_changed()
                except Exception:
                    pass

        # Either library can change which quad layers are buildable: the
        # astrometric tiers are the preferred source, the XP tiers the
        # fallback. Re-evaluate on any change to either.
        qt = getattr(self, "_quad_tab", None)
        if qt is not None and not sip.isdeleted(qt):
            try:
                qt.refresh()
            except Exception:
                pass

    def _workers_dict(self, kind: str) -> Dict[str, _GroupDownloadWorker]:
        return self._workers if kind == "spectral" else self._astro_workers

    def _rows_dict(self, kind: str) -> Dict[str, _GroupRowWidget]:
        return self._rows if kind == "spectral" else self._astro_rows

    def _group_layout_for(self, kind: str):
        return self._group_layout if kind == "spectral" else self._astro_group_layout

    def _total_lbl_for(self, kind: str):
        return self._total_lbl if kind == "spectral" else self._astro_total_lbl

    def _dir_lbl_for(self, kind: str):
        return self._dir_lbl if kind == "spectral" else self._astro_dir_lbl

    def _build_ui(self):
        self.setStyleSheet("""
            QDialog { background: #0d0d1a; color: #ddd; }
            QTabWidget::pane { border: 1px solid #2a2a3e; background: #0d0d1a; }
            QTabBar::tab {
                background: #12121f; color: #888;
                padding: 6px 18px; border: 1px solid #2a2a3e;
                border-bottom: none; border-radius: 4px 4px 0 0;
            }
            QTabBar::tab:selected { background: #1a1a2e; color: #ccd; }
            QLabel  { color: #ccc; }
            QLineEdit {
                background: #12121f; color: #ddd;
                border: 1px solid #334; border-radius: 3px; padding: 3px 6px;
            }
            QPushButton {
                background: #1a1a2e; color: #ccc;
                border: 1px solid #334; border-radius: 4px; padding: 5px 12px;
            }
            QPushButton:hover { background: #222240; }
        """)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        # ── Header ────────────────────────────────────────────────────────
        hdr = QWidget()
        hdr.setStyleSheet("background: #0a0a18; border-bottom: 1px solid #1a1a3e;")
        hdr_layout = QHBoxLayout(hdr)
        hdr_layout.setContentsMargins(20, 14, 20, 14)
        title_lbl = QLabel(self.tr("Gaia Local Library"))
        title_lbl.setStyleSheet(
            "font-size: 18px; font-weight: bold; color: #8899ee; "
            "letter-spacing: 1px; border: none;")
        hdr_layout.addWidget(title_lbl)
        hdr_layout.addStretch()
        hdr_layout.addWidget(make_help_button("gaia_database", self))
        root.addWidget(hdr)

        # ── Tabs ──────────────────────────────────────────────────────────
        tabs = QTabWidget()
        self._tabs = tabs
        root.addWidget(tabs, stretch=1)

        tabs.addTab(self._build_group_tab("spectral"), self.tr("Spectrum Library"))
        tabs.addTab(self._build_group_tab("astro"), self.tr("Astrometry"))

        # Tab: Blind Solve Index (quad-hash layers, BUILT locally from the
        # catalogs above — nothing is downloaded here). Wrapped so a missing
        # or broken module can never stop the rest of this dialog opening.
        try:
            from setiastro.saspro.gaia_quad_tab import BlindSolveIndexTab
            self._quad_tab = BlindSolveIndexTab()
            self._quad_tab.library_changed.connect(self.library_changed.emit)
            self._quad_tab_index = tabs.addTab(self._quad_tab, self.tr("Blind Solve Index"))
            # ⚠ on the tab while layers are built from an older Gaia release
            # (its first refresh ran in its constructor, before this connect)
            self._quad_tab.stale_changed.connect(self._mark_quad_tab)
            s = self._quad_tab.stale_summary()
            self._mark_quad_tab(s[0] if s else 0)
        except Exception as e:
            print(f"[GaiaDatabaseDialog] Blind Solve Index tab unavailable: {e}")
            self._quad_tab = None

        # Tab: Stellar Neighborhood Explorer (3D)
        self._neighborhood_tab = StellarNeighborhoodTab()
        self._neighborhood_tab.spectrumRequested.connect(self._show_spectrum_for_source)
        self._neighborhood_tab.installRequested.connect(self._show_neighborhood_install)
        tabs.addTab(self._neighborhood_tab, self.tr("Neighborhood Explorer"))

        # Tab: Spectrum Viewer
        viewer_tab    = QWidget()
        viewer_layout = QVBoxLayout(viewer_tab)
        viewer_layout.setContentsMargins(16, 16, 16, 16)
        viewer_layout.setSpacing(8)

        mode_row = QHBoxLayout()
        mode_lbl = QLabel(self.tr("Search by:"))
        mode_row.addWidget(mode_lbl)
        self._search_mode = QComboBox()
        self._search_mode.addItems([self.tr("Star Name (SIMBAD)"), "RA / Dec", "Gaia source_id"])
        self._search_mode.setFixedWidth(200)
        self._search_mode.setToolTip(self.tr(
            "How to find the star: a name SIMBAD knows (needs internet), RA and Dec in decimal degrees, or "
            "its Gaia source_id. Spectra come from the tiers installed on the Spectrum Library tab."))
        mode_lbl.setToolTip(self._search_mode.toolTip())
        self._search_mode.currentIndexChanged.connect(self._on_search_mode_changed)
        mode_row.addWidget(self._search_mode)
        mode_row.addStretch()
        viewer_layout.addLayout(mode_row)

        self._name_row   = QWidget()
        name_layout = QHBoxLayout(self._name_row)
        name_layout.setContentsMargins(0, 0, 0, 0)
        self._name_edit  = QLineEdit()
        self._name_edit.setPlaceholderText(self.tr("e.g. RR Lyrae, HD 209458, HD 189733…"))
        self._name_edit.setToolTip(self.tr(
            "A star name or catalog number, then Enter or Look Up. The Gaia DR4 XP library covers "
            "G ≈ 4–17: brighter stars (Vega, Sirius, Mirach) and fainter ones are not in it."))
        self._name_edit.returnPressed.connect(self._lookup_spectrum)
        name_layout.addWidget(self._name_edit, stretch=1)
        btn_name = QPushButton(self.tr("Look Up"))
        btn_name.clicked.connect(self._lookup_spectrum)
        name_layout.addWidget(btn_name)
        viewer_layout.addWidget(self._name_row)

        self._radec_row  = QWidget()
        radec_layout = QHBoxLayout(self._radec_row)
        radec_layout.setContentsMargins(0, 0, 0, 0)
        ra_lbl = QLabel(self.tr("RA (deg):"))
        radec_layout.addWidget(ra_lbl)
        self._ra_edit = QLineEdit()
        self._ra_edit.setPlaceholderText(self.tr("e.g. 279.234"))
        self._ra_edit.setFixedWidth(110)
        self._ra_edit.setToolTip(self.tr("Right ascension in decimal degrees, 0 to 360 (hours × 15), not hours."))
        ra_lbl.setToolTip(self._ra_edit.toolTip())
        self._ra_edit.returnPressed.connect(self._lookup_spectrum)
        radec_layout.addWidget(self._ra_edit)
        radec_layout.addWidget(QLabel(self.tr("Dec (deg):")))
        self._dec_edit = QLineEdit()
        self._dec_edit.setPlaceholderText(self.tr("e.g. 38.783"))
        self._dec_edit.setFixedWidth(110)
        self._dec_edit.returnPressed.connect(self._lookup_spectrum)
        radec_layout.addWidget(self._dec_edit)
        rad_lbl = QLabel(self.tr("Radius (arcsec):"))
        radec_layout.addWidget(rad_lbl)
        self._radius_edit = QLineEdit("5.0")
        self._radius_edit.setFixedWidth(60)
        self._radius_edit.setToolTip(self.tr(
            "How far from RA/Dec to look for the nearest star with a spectrum, in arcseconds. Raise it "
            "if nothing is found, for example for a high proper-motion star."))
        rad_lbl.setToolTip(self._radius_edit.toolTip())
        radec_layout.addWidget(self._radius_edit)
        btn_radec = QPushButton(self.tr("Look Up"))
        btn_radec.clicked.connect(self._lookup_spectrum)
        radec_layout.addWidget(btn_radec)
        radec_layout.addStretch()
        self._radec_row.setVisible(False)
        viewer_layout.addWidget(self._radec_row)

        self._sid_row = QWidget()
        sid_layout = QHBoxLayout(self._sid_row)
        sid_layout.setContentsMargins(0, 0, 0, 0)
        self._sid_edit = QLineEdit()
        self._sid_edit.setPlaceholderText(self.tr("Enter Gaia source_id…"))
        self._sid_edit.returnPressed.connect(self._lookup_spectrum)
        sid_layout.addWidget(self._sid_edit, stretch=1)
        btn_sid = QPushButton(self.tr("Look Up"))
        btn_sid.clicked.connect(self._lookup_spectrum)
        sid_layout.addWidget(btn_sid)
        self._sid_row.setVisible(False)
        viewer_layout.addWidget(self._sid_row)

        self._viewer_status = QLabel(
            self.tr("Search for a star by name, coordinates, or Gaia source_id."))
        self._viewer_status.setStyleSheet("color: #668; font-size: 11px;")
        viewer_layout.addWidget(self._viewer_status)

        self._spectrum_viewer = SpectrumViewerWidget()
        viewer_layout.addWidget(self._spectrum_viewer, stretch=1)

        self._source_info = QTextEdit()
        self._source_info.setReadOnly(True)
        self._source_info.setMaximumHeight(72)
        self._source_info.setStyleSheet(
            "background: #0a0a18; color: #99aacc; border: 1px solid #2a2a3e; "
            "font-size: 11px; font-family: monospace;")
        viewer_layout.addWidget(self._source_info)
        self._spectrum_tab_index = tabs.addTab(viewer_tab, self.tr("Spectrum Viewer"))

        # Tab: About
        about_tab    = QWidget()
        about_layout = QVBoxLayout(about_tab)
        about_layout.setContentsMargins(20, 20, 20, 20)
        about_text = QTextEdit()
        about_text.setReadOnly(True)
        about_text.setStyleSheet(
            "background: #0a0a18; color: #aab; border: none; font-size: 12px;")
        # One tr() per section, so editing a section re-translates only that one.
        about_text.setHtml("".join((
            self.tr("""
        <h3 style="color:#8899ee;">Gaia XP Spectral Library</h3>
        <p>Calibrated Gaia BP/RP spectra (336–1020 nm, 343 points, 2 nm step) from
        Gaia Data Release 4, stored in compact compressed SQLite databases:
        154.7 million stars from <b>G 4 to G 17</b>.</p>
        <p>DR4 publishes XP spectra as basis-function coefficients, calibrated by DPAC.
        SASpro sampled them onto its wavelength grid with GaiaXPy 3.0.0, flux only:
        the spectra carry no per-sample errors.</p>
        <p>Stars brighter than G≈4 saturate Gaia's detectors. Their XP colours come out
        0.06–0.7 mag too blue against Hipparcos, so they are left out; the brightest
        (Vega, Sirius, Arcturus, Rigel, Betelgeuse) have no XP spectrum at all. The
        Extreme and Maximum Depth groups (G 15–17) are new with DR4.</p>
        <p>Groups installed from Gaia DR3 keep working. A group that still holds DR3
        files shows an <b>Update</b> button, which downloads the DR4 files and swaps
        each one in as it finishes.</p>"""),
            self.tr("""
        <h4 style="color:#8899ee;">Lookup priority in SASpro</h4>
        <ol>
        <li>Local bulk library (these files) — instant, no network</li>
        <li>Live download cache (gaia_xp_cache.sqlite)</li>
        <li>Live Gaia archive — fallback when neither has the source</li>
        </ol>"""),
            self.tr("""
        <h4 style="color:#8899ee;">Astrometric library</h4>
        <p>The Astrometry tab installs full-depth Gaia DR4 <b>gaia_source</b> astrometry
        (RA, Dec, proper motion, parallax) split by magnitude across 41 files —
        2,000,033,276 sources, 240.6 GB at full depth. It is a far denser catalog than
        the XP spectral library, which only covers sources bright enough for usable
        BP/RP spectra. Start with the Bright tier; add depth only if your fields need it.</p>
        <p>Tiers installed from Gaia DR3 keep working. A tier that still holds DR3 files
        shows an <b>Update</b> button, which downloads the DR4 files and swaps each one
        in as it finishes.</p>"""),
            self.tr("""
        <h4 style="color:#8899ee;">Blind Solve Index</h4>
        <p>The Blind Solve Index tab builds a geometric hash of 4-star patterns
        ("quads") from the catalogs above, so SASpro can plate-solve an image with
        <b>no RA/Dec and no field of view</b> — the star pattern alone identifies
        the field. The layers are <b>built locally</b>; nothing extra is downloaded.</p>
        <p>Each layer is tied to one angular scale and solves fields roughly 2.5&times;
        to 8&times; its quad size, so the layers overlap. The Recommended set covers
        about 20&prime; to 25&deg; fields and needs nothing fainter than G&nbsp;&asymp;&nbsp;13.6,
        which lives entirely inside <code>gaia_astro_lt15.sqlite</code> from the
        Bright (G&nbsp;&lt;&nbsp;17) astrometric tier.</p>
        <p style="color:#a98;">A candidate match is accepted on a Bayesian log-odds
        test against the catalog, not an RMS threshold: a whole-sky search throws up
        thousands of coincidences that any RMS gate would wave through.
        Method after Lang et&nbsp;al. (2010), <i>AJ</i> 139, 1782.</p>"""),
            self.tr("""
        <h4 style="color:#8899ee;">Stellar Neighborhood Explorer</h4>
        <p>A 3D view of the stars around the Sun, Sun at the origin, galactic plane
        in XY. Distances come from <i>d</i> = 1000 / parallax(mas).</p>
        <p>The stars come from the installed Gaia DR4 astrometric tiers: every star whose
        parallax is measured to better than 20% (parallax more than 5 times its error)
        and whose astrometry Gaia does not flag as unreliable, out to 1,000 pc. Each tier
        adds its own magnitude range, and the Bright tier also carries the fainter stars
        within 300 pc, so the Bright tier alone shows every such star out to 300 pc.</p>
        <p style="color:#a98;">Caveat: RUWE flags <i>bad astrometric fits</i> (unresolved
        binaries, blends); it is the parallax-error cut that keeps out a clean fit whose
        parallax is simply too small to measure. Gaia saturates below G≈3, so most of
        the brightest stars (Sirius, Alpha Centauri, Procyon) are missing from the
        catalog; the explorer adds them from SASpro's own bright-star list.</p>
        <p>Until the Bright tier is Gaia DR4, the explorer uses the Gaia DR3
        neighborhood file if it is installed: every DR3 source with a usable parallax
        within 300 pc, guarded by a RUWE cut.</p>"""),
            self.tr("""
        <h4 style="color:#8899ee;">Citation</h4>
        <p>Gaia Collaboration, Prusti et al. (2016), The Gaia mission.
        <i>A&amp;A</i> 595, A1.<br>
        Gaia Collaboration, Vallenari et al. (2023), Gaia Data Release 3:
        Summary of the content and survey properties. <i>A&amp;A</i> 674, A1.<br>
        Gaia Collaboration (2026), Gaia Data Release 4: Summary of the contents
        and survey properties. <i>A&amp;A</i>, Gaia DR4 special issue.<br>
        GaiaXPy 3.0.0, which sampled the DR4 XP spectra: doi:10.5281/zenodo.24749625.<br>
        ESA/Gaia/DPAC.<br>
        <a href="https://gea.esac.esa.int/archive/" style="color:#6688cc;">
        https://gea.esac.esa.int/archive/</a></p>
        <p style="color:#556; font-size:10px;">
        Written by Franklin Marek / www.setiastro.com</p>
        """),
        )))
        about_layout.addWidget(about_text)
        tabs.addTab(about_tab, self.tr("About"))

        # Footer
        footer = QWidget()
        footer.setStyleSheet("background: #0a0a18; border-top: 1px solid #1a1a3e;")
        footer_layout = QHBoxLayout(footer)
        footer_layout.setContentsMargins(16, 8, 16, 8)
        footer_layout.addStretch()
        btn_close = QPushButton(self.tr("Close"))
        btn_close.clicked.connect(self.close)
        footer_layout.addWidget(btn_close)
        root.addWidget(footer)

    def _build_group_tab(self, kind: str) -> QWidget:
        """Builds one group-list tab (Spectrum Library or Astrometry) and stashes
        its per-kind widget references (dir label, total label, group layout)."""
        tab    = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(8)

        if kind == "spectral":
            info_text = self.tr(
                "Install Gaia DR4 XP spectral library files for offline color calibration. "
                "SASpro checks these before hitting the live Gaia archive. "
                "Interrupted downloads resume automatically — just click Install again. "
                "A tier showing Update holds Gaia DR3 files; Update replaces them with their "
                "DR4 versions."
            )
        else:
            info_text = self.tr(
                "Install Gaia DR4 astrometric library files (RA/Dec/proper motion/parallax) "
                "for plate solving and star identification, split by magnitude — start with "
                "the brightest tier and add fainter ones only as needed, same approach as "
                "the Spectrum Library tab. The Bright tier also powers the 3D Neighborhood "
                "Explorer tab. A tier showing Update holds Gaia DR3 files; Update replaces them "
                "with their DR4 versions."
            )

        info_lbl = QLabel(info_text)
        info_lbl.setWordWrap(True)
        info_lbl.setStyleSheet("color: #778; font-size: 11px; margin-bottom: 4px;")
        layout.addWidget(info_lbl)

        # Directory row
        dir_row = QHBoxLayout()
        dir_row.addWidget(QLabel(self.tr("Library folder:")))
        dir_lbl = QLabel(str(self._lib_dir(kind)))
        dir_lbl.setStyleSheet("color: #6688aa; font-size: 11px; font-family: monospace;")
        dir_lbl.setWordWrap(True)
        dir_row.addWidget(dir_lbl, stretch=1)

        btn_change_loc = QPushButton(self.tr("Change Location…"))
        # translations run past the old fixed 130 / 100 px: size from the text
        btn_change_loc.setFixedWidth(max(130, btn_change_loc.fontMetrics().horizontalAdvance(
            btn_change_loc.text()) + 28))
        btn_change_loc.setToolTip(
            self.tr("Move the library to a different drive or folder.\n"
            "Useful for keeping large files off your system drive."))
        btn_change_loc.clicked.connect(
            self._change_location_spectral if kind == "spectral"
            else self._change_location_astro)
        dir_row.addWidget(btn_change_loc)

        btn_open_dir = QPushButton(self.tr("Open Folder"))
        btn_open_dir.setFixedWidth(max(100, btn_open_dir.fontMetrics().horizontalAdvance(
            btn_open_dir.text()) + 28))
        btn_open_dir.clicked.connect(
            self._open_library_dir_spectral if kind == "spectral"
            else self._open_library_dir_astro)
        dir_row.addWidget(btn_open_dir)
        layout.addLayout(dir_row)

        # Totals row. No Count button on either tab: every group carries an
        # exact build-time n_items, so COUNT(*) over multi-GB tables would be
        # disk churn to recompute numbers we already have.
        total_row = QHBoxLayout()
        total_lbl = QLabel("")
        total_lbl.setStyleSheet("font-size: 11px; color: #556688;")
        # wraps: the mixed-release warning under it is a long sentence
        total_lbl.setWordWrap(True)
        total_row.addWidget(total_lbl, stretch=1)
        layout.addLayout(total_row)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")
        container = QWidget()
        container.setStyleSheet("background: transparent;")
        group_layout = QVBoxLayout(container)
        group_layout.setSpacing(8)
        group_layout.addStretch()
        scroll.setWidget(container)
        layout.addWidget(scroll, stretch=1)

        if kind == "spectral":
            self._dir_lbl      = dir_lbl
            self._total_lbl    = total_lbl
            self._group_layout = group_layout
        else:
            self._astro_dir_lbl      = dir_lbl
            self._astro_total_lbl    = total_lbl
            self._astro_group_layout = group_layout

        return tab

    # ── Change location ───────────────────────────────────────────────────

    def _change_location_spectral(self):
        """Button slot — no positional args, so Qt's clicked(bool) can't leak in."""
        self._change_location("spectral")

    def _change_location_astro(self):
        self._change_location("astro")

    def _open_library_dir_spectral(self):
        self._open_library_dir("spectral")

    def _open_library_dir_astro(self):
        self._open_library_dir("astro")

    def _change_location(self, kind: str = "spectral"):
        # Belt-and-suspenders: if a bare clicked.connect ever hands us
        # Qt's checked=bool, fall back to spectral rather than crashing.
        if not isinstance(kind, str):
            kind = "spectral"
        if self._workers_dict(kind):
            # the fix is on this tab: the running row's Cancel button
            row = self._rows_dict(kind).get(next(iter(self._workers_dict(kind))))
            btn = getattr(row, "_btn_cancel", None)
            if btn is not None and not sip.isdeleted(btn):
                from setiastro.saspro.widgets.guide_hint import point_at
                point_at(btn, self.tr("A download is running on this tab. Wait for it to finish, or click "
                                      "Cancel here, then change the location."))
                return
            QMessageBox.warning(self, self.tr("Downloads Active"),
                                self.tr("Please wait for active downloads to finish "
                                "before changing the library location."))
            return

        current_dir = self._lib_dir(kind)

        installed_files = [
            f for g in self._group_defs(kind) + self._legacy_defs(kind)
            for f in g.filenames
            if (current_dir / f).exists()
        ]

        dlg = _ChangeLocationDialog(current_dir, installed_files, kind=kind, parent=self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        # ── Reload library from new location and refresh UI ──────────────────
        self._refresh_library_obj(kind)
        self._dir_lbl_for(kind).setText(str(self._lib_dir(kind)))
        self._refresh_groups(kind)
        self.library_changed.emit()

    # ── Group management ──────────────────────────────────────────────────

    def _point_at_install(self, kind: str, key: Optional[str], text: str):
        """Take the user to a row's Install button on the Spectrum Library
        (kind "spectral") or Astrometry tab; key None = the first row that
        offers one. point_at switches to the tab and scrolls to the row."""
        from setiastro.saspro.widgets.guide_hint import point_at
        rows = self._rows_dict(kind)
        if key is not None:
            row = rows.get(key)
        else:
            row = next((r for r in rows.values() if not sip.isdeleted(r)
                        and not r._btn_install.isHidden()), None)
        if row is None or sip.isdeleted(row):
            return
        btn = row._btn_install
        point_at(row if btn.isHidden() else btn, text)

    def _show_neighborhood_install(self):
        # The Bright group carries the explorer's stars; its button reads
        # Install, Resume or Update.
        row = self._rows_dict("astro").get("astro_bright")
        btn = row._btn_install.text() if row is not None and not sip.isdeleted(row) \
            else self.tr("Install")
        self._point_at_install(
            "astro", "astro_bright",
            self.tr("Click {0} to download the Bright group, which holds the Neighborhood "
                    "Explorer's stars, then go back to the Neighborhood Explorer tab.").format(btn))

    def _refresh_groups(self, kind: str = "spectral"):
        rows = self._rows_dict(kind)
        group_layout = self._group_layout_for(kind)
        for row in rows.values():
            group_layout.removeWidget(row)
            row.deleteLater()
        rows.clear()

        lib_dir = self._lib_dir(kind)
        legacy = [g for g in self._legacy_defs(kind)
                  if any((lib_dir / f).exists() for f in g.filenames)]
        for g in self._group_defs(kind) + legacy:
            installed = [f for f in g.filenames if (lib_dir / f).exists()]
            missing   = [f for f in g.filenames if not (lib_dir / f).exists()]
            total_mb  = sum(
                (lib_dir / f).stat().st_size / (1024 * 1024)
                for f in installed
            )
            outdated = self._outdated_files(kind, g, installed)
            status = GroupStatus(
                group=g,
                installed=installed,
                missing=missing,
                total_mb=total_mb,
                total_spectra=0,
                outdated=[f for f, _ in outdated],
                outdated_releases=[r for _, r in outdated],
            )
            row = _GroupRowWidget(status)
            row.install_requested.connect(lambda key, k=kind: self._on_install(key, k))
            row.remove_requested.connect(lambda key, k=kind: self._on_remove(key, k))
            row.browse_requested.connect(lambda key, k=kind: self._on_browse(key, k))
            group_layout.insertWidget(group_layout.count() - 1, row)
            rows[status.group.key] = row

        # One download finishing rebuilds every row. Rows of downloads still
        # running stay in their downloading state, with their last progress:
        # they used to come back showing Install/Update with no progress bar,
        # and a click started a second download of the same group.
        for key, worker in self._workers_dict(kind).items():
            row = rows.get(key)
            if row is None:
                continue
            row.set_downloading(True, cancel_cb=worker.cancel)
            last = self._last_progress.get((kind, key), {})
            if "file" in last:
                row.update_file_progress(*last["file"])
            if "group" in last:
                row.update_group_progress(*last["group"])

        self._update_total_label(kind)

    def _update_total_label(self, kind: str):
        """
        Sum the exact build-time counts of fully-installed groups. No COUNT(*)
        anywhere: every group knows its own row count from when it was built.
        """
        defs     = self._group_defs(kind)
        lib_dir  = self._lib_dir(kind)
        n_groups = self._n_installed_groups(kind)
        unit     = self.tr("spectra") if kind == "spectral" else self.tr("stars")

        installed_total = sum(
            (g.n_items or 0) for g in defs
            if g.n_items is not None
            and all((lib_dir / f).exists() for f in g.filenames)
        )
        catalog_total = sum(g.n_items or 0 for g in defs)

        if installed_total:
            txt = self.tr("{0}/{1} groups installed  ·  "
                          "{2:,} {3} installed "
                          "of {4:,} in the catalog").format(
                n_groups, len(defs), installed_total, unit, catalog_total)
        else:
            txt = self.tr("{0}/{1} groups installed  ·  "
                          "{2:,} {3} available").format(
                n_groups, len(defs), catalog_total, unit)

        mix = self._release_mix_warning(kind)
        if mix:
            import html as _html
            txt = (f"{_html.escape(txt)}<br>"
                   f"<span style='color:#e0a040;'>⚠ {_html.escape(mix)}</span>")
        self._total_lbl_for(kind).setText(txt)

    def _release_mix_warning(self, kind: str) -> str:
        """
        Non-empty when this tab's installed files come from more than one Gaia
        release, i.e. a DR3 -> DR4 upgrade that is only part done. Tools keep
        working on a mix, but stars near tier edges can repeat or go missing,
        and the Neighborhood Explorer only colours stars from XP tiers of its
        own release.
        """
        try:
            counts = dict(self._library_obj(kind).release_counts())
            if kind != "spectral":
                nb = get_neighborhood_library().release()
                if nb:
                    counts[nb] = counts.get(nb, 0) + 1
        except Exception:
            return ""
        if len(counts) < 2:
            return ""
        return self.tr("Mixed Gaia releases installed: {0}. Each tool still "
                       "works, but stars near tier edges can repeat or be "
                       "missing. Click Update on each tier that shows it.").format(
            describe_releases(counts))

    def _n_installed_groups(self, kind: str = "spectral") -> int:
        lib_dir = self._lib_dir(kind)
        return sum(1 for g in self._group_defs(kind)
                   if all((lib_dir / f).exists() for f in g.filenames))

    def _on_install(self, key: str, kind: str = "spectral"):
        group_def = self._find_group(kind, key)
        if group_def.legacy:
            return
        lib_dir   = self._lib_dir(kind)
        missing   = [f for f in group_def.filenames if not (lib_dir / f).exists()]
        # Update: older-release files are downloaded again beside themselves
        outdated  = [f for f, _ in self._outdated_files(
            kind, group_def, [f for f in group_def.filenames if (lib_dir / f).exists()])]
        missing   = missing + outdated

        if not missing:
            return

        rows = self._rows_dict(kind)
        row = rows.get(key)
        if row is None or key in self._workers_dict(kind):
            # (already downloading: a second worker would orphan the first)
            return

        worker = _GroupDownloadWorker(
            group_def, missing, lib_dir,
            download_bases=self._download_bases(kind), parent=None)
        self._workers_dict(kind)[key] = worker
        self._last_progress.pop((kind, key), None)

        row.set_downloading(True, cancel_cb=worker.cancel)

        # Progress goes to the row shown now, looked up by key: rows are
        # rebuilt whenever another download finishes.
        worker.file_progress.connect(
            lambda d, t, m, key=key, k=kind: self._on_download_progress(k, key, "file", d, t, m))
        worker.group_progress.connect(
            lambda d, t, key=key, k=kind: self._on_download_progress(k, key, "group", d, t))
        worker.file_done.connect(
            lambda fname, ok, k=kind: self._on_file_done(fname, ok, k))
        worker.group_finished.connect(
            lambda ok, msg, key=key, k=kind: self._on_group_finished(key, ok, msg, k))
        worker.cancelled.connect(
            lambda key=key, k=kind: self._on_cancelled(key, k))
        worker.start()

    def _on_file_done(self, fname: str, ok: bool, kind: str = "spectral"):
        if ok:
            self._swap_in_update(fname, kind)
            self._refresh_library_obj(kind)

    def _on_download_progress(self, kind: str, key: str, which: str, *args):
        if sip.isdeleted(self):
            return
        self._last_progress.setdefault((kind, key), {})[which] = args
        row = self._rows_dict(kind).get(key)
        if row is None or sip.isdeleted(row):
            return
        if which == "file":
            row.update_file_progress(*args)
        else:
            row.update_group_progress(*args)

    def _end_download(self, key: str, kind: str) -> bool:
        """
        A download's last signal (finished or cancelled): reset its row, drop
        its worker. False when this window is already gone -- deleted with
        its parent mid-download (see __init__) -- and the caller must not
        touch it any further.
        """
        self._last_progress.pop((kind, key), None)
        alive = not sip.isdeleted(self)
        row = self._rows_dict(kind).get(key) if alive else None
        if row is not None and not sip.isdeleted(row):
            row.set_downloading(False)
        # parent=None (a child thread of this WA_DeleteOnClose dialog was deleted
        # with it while still downloading): let run() return -- it does right
        # after emitting its last signal -- before dropping the last reference.
        worker = self._workers_dict(kind).pop(key, None)
        if worker:
            worker.wait()
        if not alive:
            # Files already swapped in stay; other tools see them.
            self._refresh_library_obj(kind)
        return alive

    def _on_group_finished(self, key: str, ok: bool, msg: str, kind: str = "spectral"):
        failure = getattr(self._workers_dict(kind).get(key), "failure", None)
        if not self._end_download(key, kind):
            return

        self._refresh_library_obj(kind)
        self._refresh_groups(kind)
        self.library_changed.emit()

        # Updates some other tool still held: swapped in at the next start.
        pending = getattr(self, "_pending_updates", {}).pop(kind, set())
        pending = {f for f in pending if _update_path(self._lib_dir(kind) / f).exists()}
        if pending:
            msg += "\n\n" + (
                self.tr("One updated file is still in use; it replaces the old one the "
                        "next time SASpro starts.") if len(pending) == 1 else
                self.tr("{0} updated files are still in use; they replace the old ones the "
                        "next time SASpro starts.").format(len(pending)))

        if ok:
            if not self._offer_quad_rebuild(msg):
                QMessageBox.information(self, self.tr("Install Complete"), msg)
            return
        self._show_download_failure(key, kind, msg, failure)

    # ── Download failures: plain words, things to try, the file's link ────

    def _download_failure_text(self, kind_: str, code: Optional[int], host: str,
                               lib_dir: Path) -> str:
        """What happened and what to try, for _download_failure_kind's kinds;
        "" for anything else (the raw message is shown then)."""
        if kind_ == "dns":
            return self.tr(
                "SASpro couldn't look up the address of the download server ({0}). "
                "Your internet connection may be fine: something on this computer or "
                "network is blocking or failing that one lookup.\n"
                "\n"
                "Things to try:\n"
                "•  Download in Browser, below. Browsers often look addresses up their "
                "own way, so they can work when SASpro can't.\n"
                "•  Turn off a VPN, a Pi-hole or router filter, or an antivirus \"web "
                "protection\" feature, then click Try Again.\n"
                "•  Set this computer's DNS server to 1.1.1.1 or 8.8.8.8.").format(host)
        if kind_ == "refused":
            return self.tr(
                "The connection to the download server ({0}) was refused before it got "
                "there. The server itself is up: something on this computer or network "
                "turned the connection away.\n"
                "\n"
                "Things to try:\n"
                "•  Download in Browser, below. If your browser can download the file, "
                "the block is on SASpro only: allow SASpro through your firewall or "
                "antivirus.\n"
                "•  Turn off a VPN or proxy, then click Try Again.").format(host)
        if kind_ == "timeout":
            return self.tr(
                "The download server ({0}) stopped answering. Either the internet "
                "connection dropped, or something between this computer and the server "
                "is quietly blocking it.\n"
                "\n"
                "Things to try:\n"
                "•  Check the internet connection, then click Try Again. A part-downloaded "
                "file carries on where it stopped.\n"
                "•  Download in Browser, below. If your browser can download the file, "
                "allow SASpro through your firewall or antivirus.\n"
                "•  Turn off a VPN, or try another network, such as a phone "
                "hotspot.").format(host)
        if kind_ == "offline":
            return self.tr(
                "This computer can't reach the internet right now ({0} is out of reach). "
                "Check the network connection, then click Try Again.").format(host)
        if kind_ == "http":
            return self.tr(
                "The download server answered with an error (HTTP {0}). That is on the "
                "server's side, not yours, and usually passes. Try again in a while; if "
                "it keeps happening, let SetiAstro know at www.setiastro.com.").format(code)
        if kind_ == "disk_full":
            return self.tr(
                "There isn't enough free space for this file in the library folder "
                "({0}). Free some space, or use Change Location to move the library to "
                "a drive with more room, then click Try Again.").format(lib_dir)
        if kind_ == "no_write":
            return self.tr(
                "SASpro can't write to the library folder ({0}). Check that the drive is "
                "connected, or use Change Location to pick a folder you can write to, "
                "then click Try Again.").format(lib_dir)
        return ""

    def _show_download_failure(self, key: str, kind: str, msg: str,
                               failure: Optional[dict]):
        """The Download Failed prompt: what went wrong in plain words with
        things to try (raw error under Show details), Try Again, the failed
        file's link in the browser, and Use Files You Have…"""
        from urllib.parse import urlparse
        from urllib.request import getproxies
        from setiastro.saspro.widgets.action_prompt import Action, ask_action

        group_def = self._find_group(kind, key)
        lib_dir = self._lib_dir(kind)
        failure = failure or {}
        fname, url = failure.get("file", ""), failure.get("url", "")
        text, details = msg, ""
        if fname and url:
            host = urlparse(url).hostname or url
            kind_, code = _download_failure_kind(failure.get("error"))
            explain = self._download_failure_text(kind_, code, host, lib_dir)
            try:
                proxies = getproxies()
            except Exception:
                proxies = {}
            proxy = proxies.get("https") or proxies.get("http") or proxies.get("all") or ""
            if explain:
                text = self.tr("{0} didn't download.").format(fname) + "\n\n" + explain
                if proxy and kind_ in ("dns", "refused", "timeout"):
                    text += "\n\n" + self.tr(
                        "SASpro sends downloads through a proxy ({0}), set by an "
                        "HTTPS_PROXY variable or the system's proxy settings. If that "
                        "proxy isn't running, every download fails this way: remove the "
                        "setting or start the proxy, then restart SASpro.").format(proxy)
                done, total = failure.get("done", 0), failure.get("total", 0)
                if done:
                    text += "\n\n" + self.tr(
                        "{0} of {1} files finished before this one failed; Try Again "
                        "skips them.").format(done, total)
            outdated = self._outdated_names(kind, group_def)
            needed = [f for f in group_def.filenames
                      if not (lib_dir / f).exists() or f in outdated or f == fname]
            lines = [self.tr("Error:") + f" {failure.get('error')}"]
            if proxy:
                lines.append(self.tr("Proxy:") + f" {proxy}")
            lines += ["", self.tr("Links to the files still needed:")]
            lines += [self._download_base(kind) + f for f in needed]
            details = "\n".join(lines)

        actions = [Action("resume", self.tr("Try Again"), "recommended",
                          self.tr("Downloads the files still missing; files that finished "
                                  "are skipped."))]
        if url:
            actions.append(Action(
                "browser", self.tr("Download in Browser"), "advanced",
                self.tr("Opens {0} in your web browser. When it has finished, pick it "
                        "with Use Files You Have…").format(fname)))
        actions.append(Action(
            "browse", self.tr("Use Files You Have…"), "advanced",
            self.tr("Picks tier files you already downloaded and copies them into the "
                    "library folder.")))
        choice = ask_action(self, self.tr("Download Failed"), text, actions,
                            details=details, icon="error")
        if choice == "resume":
            self._on_install(key, kind)
        elif choice == "browse":
            self._on_browse(key, kind)
        elif choice == "browser":
            self._download_in_browser(key, kind, fname, url, details)

    def _download_in_browser(self, key: str, kind: str, fname: str, url: str,
                             details: str):
        """Open the failed file's link in the default browser (or copy it when
        no browser opens), then offer Use Files You Have… for the result."""
        from PyQt6.QtCore import QUrl
        from PyQt6.QtGui import QDesktopServices
        from PyQt6.QtWidgets import QApplication
        from setiastro.saspro.widgets.action_prompt import Action, ask_action

        if QDesktopServices.openUrl(QUrl(url)):
            text = self.tr(
                "Your browser is downloading {0}. When it has finished, click Use Files "
                "You Have… and pick the file: SASpro checks it and copies it into the "
                "library.").format(fname)
        else:
            QApplication.clipboard().setText(url)
            text = self.tr(
                "SASpro couldn't open a web browser, so the link is copied instead. "
                "Paste it into a browser to download {0}, then click Use Files You "
                "Have… and pick the file.").format(fname)
        group_def = self._find_group(kind, key)
        lib_dir = self._lib_dir(kind)
        outdated = self._outdated_names(kind, group_def)
        more = [f for f in group_def.filenames
                if f != fname and (not (lib_dir / f).exists() or f in outdated)]
        if more:
            text += "\n\n" + self.tr(
                "This group needs {0} more file(s). Try Again downloads them, or get "
                "each one the same way: Show details lists the links.").format(len(more))
        choice = ask_action(
            self, self.tr("Download in Browser"), text,
            [Action("browse", self.tr("Use Files You Have…"), "recommended",
                    self.tr("Picks tier files you already downloaded and copies them into "
                            "the library folder."))],
            details=details, icon="info", cancel_label=self.tr("Later"))
        if choice == "browse":
            self._on_browse(key, kind)

    def _outdated_names(self, kind: str, group_def) -> List[str]:
        lib_dir = self._lib_dir(kind)
        return [f for f, _ in self._outdated_files(
            kind, group_def, [f for f in group_def.filenames if (lib_dir / f).exists()])]

    def _mark_quad_tab(self, n_stale: int):
        i = getattr(self, "_quad_tab_index", -1)
        if i < 0:
            return
        self._tabs.setTabText(i, self.tr("Blind Solve Index") + ("  ⚠" if n_stale else ""))
        self._tabs.setTabToolTip(i, self.tr(
            "Some layers were built from an older Gaia release than the catalog now "
            "installed. Open this tab to rebuild them.") if n_stale else "")

    def _offer_quad_rebuild(self, msg: str) -> bool:
        """
        After an install or Update finishes: when built blind-solve layers now
        come from an older Gaia release than the catalog (DR3 layers after a
        DR4 update), the completion message offers the rebuild. Asked once per
        dialog session; the tab keeps its ⚠ either way. True when it showed
        the message itself.
        """
        qt = getattr(self, "_quad_tab", None)
        if qt is None or getattr(self, "_quad_rebuild_offered", False):
            return False
        summary = qt.stale_summary()
        if not summary:
            return False
        self._quad_rebuild_offered = True
        from setiastro.saspro.widgets.action_prompt import Action, ask_action
        text = msg + "\n\n" + self.tr(
            "Your blind-solve index ({0} layer(s)) was built from Gaia {1}. Rebuild it "
            "from the Gaia {2} catalog now installed?").format(*summary)
        choice = ask_action(
            self, self.tr("Install Complete"), text,
            [Action("rebuild", self.tr("Rebuild Index"), "recommended",
                    self.tr("Opens the Blind Solve Index tab and rebuilds those layers from "
                            "the Gaia data on this computer. Nothing is downloaded."))],
            icon="info", cancel_label=self.tr("Later"))
        if choice == "rebuild":
            self._tabs.setCurrentWidget(qt)
            qt.rebuild_stale()
        return True

    def _on_cancelled(self, key: str, kind: str = "spectral"):
        if not self._end_download(key, kind):
            return
        self._refresh_library_obj(kind)
        self._refresh_groups(kind)

    def _on_remove(self, key: str, kind: str = "spectral"):
        group_def = self._find_group(kind, key)
        lib_dir   = self._lib_dir(kind)
        installed = [f for f in group_def.filenames if (lib_dir / f).exists()]
        total_gb  = sum(
            (lib_dir / f).stat().st_size / (1024 * 1024 * 1024)
            for f in installed
        )

        if kind == "spectral":
            fallback_note = self.tr("SASpro will fall back to live Gaia archive downloads for "
                                    "sources in this magnitude range.")
        elif key == "astro_neighborhood":
            if get_neighborhood_library().uses_tiers():
                fallback_note = self.tr("The Neighborhood Explorer already reads the installed "
                                        "Gaia DR4 tiers, so nothing changes there.")
            else:
                fallback_note = self.tr("The Neighborhood Explorer will then show only the "
                                        "built-in naked-eye stars until the Bright group is "
                                        "installed or updated to Gaia DR4.")
        else:
            fallback_note = self.tr("SASpro will no longer have offline star positions for this "
                                    "magnitude range.")

        from setiastro.saspro.widgets.action_prompt import Action, ask_action
        reply = ask_action(
            self, self.tr("Remove Group"),
            self.tr("Delete all installed files for '{0}'?\n"
                    "\n"
                    "{1}").format(_tr(group_def.label), fallback_note),
            [Action("keep", self.tr("Keep the Files"), "recommended",
                    self.tr("Leaves this tier installed.")),
             Action("remove", self.tr("Delete Files"), "risky",
                    self.tr("Deletes {0} file(s) and frees {1:.1f} GB. Getting them back means "
                            "downloading them again.").format(len(installed), total_gb))],
            icon="question")
        if reply != "remove":
            return

        lib = self._library_obj(kind)
        if kind != "spectral":
            try:
                get_neighborhood_library().close()    # it holds the tiers open too
            except Exception:
                pass
        for fname in installed:
            lib.close_file(fname)
            path = lib_dir / fname
            try:
                path.unlink(missing_ok=True)
            except Exception as e:
                QMessageBox.critical(self, self.tr("Error"), self.tr("Could not delete {0}:\n{1}").format(fname, e))
                break
        # Half-finished downloads a dropped connection left for Resume Download,
        # and Update downloads (finished or not) for files that are now gone.
        for fname in group_def.filenames:
            _discard_partial_download(lib_dir / fname)
            new = _update_path(lib_dir / fname)
            _discard_partial_download(new)
            if not (lib_dir / fname).exists():
                try:
                    new.unlink(missing_ok=True)
                except Exception:
                    pass

        self._refresh_library_obj(kind)
        self._refresh_groups(kind)
        self.library_changed.emit()

    def _on_browse(self, key: str, kind: str = "spectral"):
        group_def = self._find_group(kind, key)
        lib_dir   = self._lib_dir(kind)
        # Files from an older release count too: an Update row takes its new
        # files this way (they go in beside the old ones and swap in).
        missing   = [f for f in group_def.filenames if not (lib_dir / f).exists()]
        missing  += [f for f in self._outdated_names(kind, group_def) if f not in missing]

        if not missing:
            QMessageBox.information(self, self.tr("Already Installed"),
                                    self.tr("{0} is already fully installed.").format(_tr(group_def.label)))
            return

        start_dir = getattr(self, "_last_browse_dir", "") or str(
            Path.home() / "Downloads" if (Path.home() / "Downloads").is_dir() else lib_dir)
        path, _ = QFileDialog.getOpenFileName(
            self, self.tr("Locate a file for '{0}'").format(_tr(group_def.label)), start_dir,
            "SQLite files (*.sqlite);;All files (*)")
        if not path:
            return

        selected_path = Path(path)
        self._last_browse_dir = str(selected_path.parent)

        # A browser saves a second copy as "name (1).sqlite"
        import re
        picked = re.sub(r"\s*\(\d+\)(?=\.[^.]+$)", "", selected_path.name)
        if picked not in missing:
            QMessageBox.warning(
                self, self.tr("Not a File for This Group"),
                self.tr("{0} isn't one of the files {1} needs. It needs:\n\n{2}").format(
                    selected_path.name, _tr(group_def.label),
                    "\n".join(f"  {f}" for f in missing)))
            return

        found_others = []
        for fname in missing:
            candidate = selected_path.parent / fname
            if fname != picked and candidate.exists() and candidate != selected_path:
                found_others.append((fname, candidate))

        to_install = [(picked, selected_path)]
        if found_others:
            from setiastro.saspro.widgets.action_prompt import Action, ask_action
            names_list = "\n".join(f"  {f}" for f, _ in found_others)
            try:
                size_mb = sum(p.stat().st_size for _, p in to_install + found_others) / (1024 * 1024)
            except OSError:
                size_mb = 0.0
            size_str = f"{size_mb / 1024:.1f} GB" if size_mb >= 1024 else f"{size_mb:.0f} MB"
            # Cancel / Esc keeps the old No: only the picked file
            reply = ask_action(
                self, self.tr("Additional Files Found"),
                self.tr("Found {0} other file(s) for '{1}' in the same folder:\n"
                        "\n"
                        "{2}").format(len(found_others), _tr(group_def.label), names_list),
                [Action("all", self.tr("Install All"), "recommended",
                        self.tr("Copies all {0} files into the library folder, {1} in all.").format(
                            len(found_others) + 1, size_str))],
                icon="question", cancel_label=self.tr("Only the Picked File"))
            if reply == "all":
                to_install.extend(found_others)

        copied, waiting = 0, 0
        for fname, src in to_install:
            dest = lib_dir / fname
            # The same checks a download gets: a real database, and not the
            # older release this group is replacing.
            try:
                _verify_sqlite_download(src, 0, 0)
            except IOError as e:
                QMessageBox.warning(self, self.tr("Can't Use This File"),
                                    self.tr("{0} can't be used: {1}").format(src.name, e))
                continue
            rel = _file_release(src)
            if _release_older(rel, group_def.release):
                QMessageBox.warning(
                    self, self.tr("Can't Use This File"),
                    self.tr("{0} is from Gaia {1}, but {2} now needs Gaia {3}. Download "
                            "the new file instead.").format(
                        src.name, rel, _tr(group_def.label), group_def.release))
                continue
            try:
                if dest.exists():
                    # An Update: in beside the installed file, then swapped in
                    shutil.copy2(src, _update_path(dest))
                    if not self._swap_in_update(fname, kind):
                        waiting += 1
                else:
                    shutil.copy2(src, dest)
                copied += 1
            except Exception as e:
                QMessageBox.critical(self, self.tr("Error"), self.tr("Could not copy {0}:\n{1}").format(fname, e))

        if copied > 0:
            self._refresh_library_obj(kind)
            self._refresh_groups(kind)
            self.library_changed.emit()
        if waiting:
            getattr(self, "_pending_updates", {}).pop(kind, None)
            QMessageBox.information(
                self, self.tr("Install Complete"),
                self.tr("One updated file is still in use; it replaces the old one the "
                        "next time SASpro starts.") if waiting == 1 else
                self.tr("{0} updated files are still in use; they replace the old ones the "
                        "next time SASpro starts.").format(waiting))

    def _open_library_dir(self, kind: str = "spectral"):
        import subprocess, sys
        d = str(self._lib_dir(kind))
        if sys.platform == "win32":
            os.startfile(d)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", d])
        else:
            subprocess.Popen(["xdg-open", d])

    # ── Cross-tab: Neighborhood Explorer -> Spectrum Viewer ───────────────

    def _show_spectrum_for_source(self, source_id):
        """
        Right-click a star in the 3D explorer -> "View XP Spectrum". Opens a
        non-modal popup rather than yanking the user off the Neighborhood tab,
        so the 3D view keeps its camera and several spectra can sit open at once.

        source_id arrives as a Python int via an `object` signal — a bare `int`
        signal would truncate the 64-bit Gaia id to 32 bits.
        """
        try:
            sid = int(source_id)
        except Exception:
            return

        # Already open for this star? Raise it instead of stacking a duplicate.
        self._spectrum_popups = [
            p for p in self._spectrum_popups if not sip.isdeleted(p)]
        for p in self._spectrum_popups:
            if p.windowTitle().endswith(str(sid)):
                p.raise_()
                p.activateWindow()
                return

        release = None
        tab = getattr(self, "_neighborhood_tab", None)
        if tab is not None:
            try:
                release = tab.data_release()
            except Exception:
                release = None
        try:
            dlg = SpectrumPopupDialog(sid, parent=self, release=release)
            self._spectrum_popups.append(dlg)
            dlg.destroyed.connect(
                lambda *_: self._prune_spectrum_popups())
            dlg.show()
            dlg.raise_()
            dlg.activateWindow()
        except Exception as e:
            QMessageBox.warning(self, self.tr("Spectrum"),
                                self.tr("Could not open spectrum for {0}:\n{1}").format(sid, e))

    def _prune_spectrum_popups(self):
        try:
            self._spectrum_popups = [
                p for p in self._spectrum_popups if not sip.isdeleted(p)]
        except Exception:
            self._spectrum_popups = []

    # ── Spectrum viewer  (unchanged — spectral only) ───────────────────────

    def _on_search_mode_changed(self, index: int):
        self._name_row.setVisible(index == 0)
        self._radec_row.setVisible(index == 1)
        self._sid_row.setVisible(index == 2)

    def _lookup_spectrum(self):
        mode = self._search_mode.currentIndex()
        ra = dec = None
        sid   = None
        label = ""

        # Name and RA/Dec searches look only in the installed XP tiers.
        if mode in (0, 1) and not self._library.installed_bands():
            self._viewer_status.setText(
                self.tr("No Spectrum Library tier is installed, and searches by name or RA/Dec look "
                        "only in the installed tiers."))
            self._point_at_install(
                "spectral", None,
                self.tr("Install a tier here first, then search again on the Spectrum Viewer tab."))
            return

        if mode == 0:
            name = self._name_edit.text().strip()
            if not name:
                from setiastro.saspro.widgets.guide_hint import point_at
                point_at(self._name_edit,
                         self.tr("Type a star name here, then press Enter or click Look Up."))
                return
            self._viewer_status.setText(self.tr("Resolving '{0}' via SIMBAD…").format(name))
            QApplication.processEvents()
            try:
                from setiastro.saspro import cds_health
                from astropy.coordinates import SkyCoord

                try:
                    s = cds_health.simbad_client()
                    s.add_votable_fields("ids", "ra", "dec")
                    result = s.query_object(name)
                except Exception:
                    result = None

                if result is not None and len(result) > 0:
                    ids_col = None
                    for col in result.colnames:
                        if col.upper() == "IDS":
                            ids_col = col
                            break
                    # SIMBAD's Gaia ids are DR3 ids: only DR3 files can hold
                    # them. With none installed, go straight to the positional
                    # search below, which is right for any release.
                    try:
                        has_dr3 = "DR3" in self._library.release_counts()
                    except Exception:
                        has_dr3 = True

                    if ids_col is not None and has_dr3:
                        ids_str = str(result[ids_col][0])
                        for part in ids_str.split("|"):
                            part = part.strip()
                            if part.startswith("Gaia DR3 "):
                                try:
                                    sid = int(part.replace("Gaia DR3 ", "").strip())
                                    label = name
                                    self._viewer_status.setText(
                                        self.tr("Resolved '{0}' → Gaia DR3 {1} — searching library…").format(name, sid))
                                    QApplication.processEvents()

                                    # A DR3 id from SIMBAD: search DR3 files
                                    # only. A miss falls to the positional
                                    # search below.
                                    spec = self._library.get_spectrum(
                                        sid, release="DR3")
                                    if spec is not None:
                                        info = self._library.get_source_info(
                                            sid, release="DR3")
                                        if info:
                                            label = self.tr("{0}  →  source {1}  "
                                                            "(G={2:.2f})").format(name, sid, info['gmag'])
                                            self._source_info.setPlainText(
                                                f"source_id: {sid}\n"
                                                f"RA: {info['ra']:.6f}°    Dec: {info['dec']:.6f}°    "
                                                f"G mag: {info['gmag']:.3f}")
                                        else:
                                            self._source_info.setPlainText(f"source_id: {sid}")
                                        self._spectrum_viewer.show_spectrum(spec, title=label)
                                        self._viewer_status.setText(self.tr("Spectrum loaded — local library"))
                                        return
                                    else:
                                        self._viewer_status.setText(
                                            self.tr("Gaia DR3 {0} found in SIMBAD but not in installed library groups — trying positional fallback…").format(sid))
                                        QApplication.processEvents()
                                except ValueError:
                                    pass
                                break

                    try:
                        ra_val  = float(result["RA"][0])
                        dec_val = float(result["DEC"][0])
                    except Exception:
                        coord = SkyCoord.from_name(name)
                        ra_val, dec_val = coord.ra.deg, coord.dec.deg

                    ra, dec = ra_val, dec_val
                    label = name
                    self._viewer_status.setText(
                        self.tr("Resolved {0} → RA={1:.5f}°  Dec={2:.5f}°  — searching…").format(name, ra, dec))
                    QApplication.processEvents()
                else:
                    coord = SkyCoord.from_name(name)
                    ra, dec = coord.ra.deg, coord.dec.deg
                    label = name
                    self._viewer_status.setText(
                        self.tr("Resolved {0} → RA={1:.5f}°  Dec={2:.5f}°  — searching…").format(name, ra, dec))
                    QApplication.processEvents()

            except Exception as e:
                self._viewer_status.setText(
                    self.tr("Could not resolve '{0}' via SIMBAD: {1}").format(name, e))
                return

        elif mode == 1:
            try:
                ra  = float(self._ra_edit.text().strip())
                dec = float(self._dec_edit.text().strip())
                label = f"RA={ra:.5f}° Dec={dec:.5f}°"
            except ValueError:
                self._viewer_status.setText(self.tr("Invalid RA or Dec — enter decimal degrees."))
                from setiastro.saspro.widgets.guide_hint import point_at
                bad = self._ra_edit
                try:
                    float(self._ra_edit.text().strip())
                    bad = self._dec_edit
                except ValueError:
                    pass
                point_at(bad, self.tr("Type RA and Dec in decimal degrees (for example 279.234 and 38.783), "
                                      "then press Enter or click Look Up."))
                return

        elif mode == 2:
            try:
                sid = int(self._sid_edit.text().strip())
            except ValueError:
                self._viewer_status.setText(self.tr("Invalid source_id — must be an integer."))
                from setiastro.saspro.widgets.guide_hint import point_at
                point_at(self._sid_edit,
                         self.tr("Type the star's Gaia source_id here (a whole number), then press Enter."))
                return

        spec = None

        if sid is not None:
            spec = self._library.get_spectrum(sid)
            info = self._library.get_source_info(sid)
            if info:
                ra, dec = info["ra"], info["dec"]
                label = self.tr("Gaia source {0}  (G={1:.2f})").format(sid, info['gmag'])
            else:
                label = self.tr("Gaia source {0}").format(sid)

        elif ra is not None and dec is not None:
            try:
                radius = float(self._radius_edit.text().strip()) if mode == 1 else 5.0
            except ValueError:
                radius = 5.0

            search_radii = [radius, 30.0, 120.0, 600.0] if mode == 0 else [radius]

            result = None
            for r in search_radii:
                result = self._library.find_nearest(ra, dec, radius_arcsec=r)
                if result is not None:
                    if r > radius and mode == 0:
                        self._viewer_status.setText(
                            self.tr("Found at {0:.0f}\" (SIMBAD/Gaia epoch offset) — loading…").format(r))
                        QApplication.processEvents()
                    break

            if result is None:
                self._viewer_status.setText(
                    self.tr("No spectrum found within {0:.0f}\" of {1}. Try RA/Dec mode or source_id directly. Note: stars brighter than G 4 are not in the Gaia DR4 XP library.").format(search_radii[-1], label))
                self._spectrum_viewer.clear()
                self._source_info.clear()
                return

            sid, sep = result
            spec = self._library.get_spectrum(sid)
            info = self._library.get_source_info(sid)
            if info:
                label = self.tr("{0}  →  source {1}  "
                                "(G={2:.2f}, sep={3:.2f}\")").format(label, sid, info['gmag'], sep)
            else:
                label = self.tr("{0}  →  source {1}  (sep={2:.2f}\")").format(label, sid, sep)

        if spec is None and sid is not None:
            spec = get_spectrum_any(sid)

        if spec is None:
            self._viewer_status.setText(
                self.tr("No spectrum found for {0}. The relevant magnitude group may not be installed.").format(label))
            self._spectrum_viewer.clear()
            self._source_info.clear()
            return

        if sid is not None:
            info = self._library.get_source_info(sid)
            if info:
                self._source_info.setPlainText(
                    f"source_id: {sid}\n"
                    f"RA: {info['ra']:.6f}°    Dec: {info['dec']:.6f}°    "
                    f"G mag: {info['gmag']:.3f}")
            else:
                self._source_info.setPlainText(f"source_id: {sid}")
        else:
            self._source_info.clear()

        self._spectrum_viewer.show_spectrum(spec, title=label)
        if self._library.has_spectrum(sid):
            self._viewer_status.setText(self.tr("Spectrum loaded — local library"))
        else:
            self._viewer_status.setText(self.tr("Spectrum loaded — live cache"))

    def closeEvent(self, event):
        self._shutdown()
        super().closeEvent(event)

    def reject(self):
        # Esc deletes this WA_DeleteOnClose dialog without a closeEvent, so the
        # cleanup (tab shutdown, cancel + wait for downloads) must run here too.
        self._shutdown()
        super().reject()

    def _shutdown(self):
        for _t in (getattr(self, "_neighborhood_tab", None),
                   getattr(self, "_quad_tab", None)):
            if _t is not None:
                try:
                    _t.shutdown()
                except Exception:
                    pass
        try:
            QSettings("SetiAstro", "SASpro").setValue(
                "GaiaDatabaseDialog/geometry", self.saveGeometry())
        except Exception:
            pass
        for workers_dict in (self._workers, self._astro_workers):
            for worker in list(workers_dict.values()):
                worker.cancel()
                worker.wait()
            workers_dict.clear()


# ── Public entry point ────────────────────────────────────────────────────────

def open_gaia_database_dialog(parent=None) -> GaiaDatabaseDialog:
    dlg = GaiaDatabaseDialog(parent=parent)
    dlg.show()
    return dlg