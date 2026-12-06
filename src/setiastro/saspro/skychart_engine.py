#saspro/skychart_engine.py
# Copyright (C) Franklin Marek / SetiAstro. Part of Seti Astro Suite Pro (GPLv3).
# =============================================================================
#  Sky chart engine
#
#  Annotated sky charts as vector graphics (SVG / PDF) or raster images: stars
#  with halos, deep-sky objects drawn to scale, constellation lines, borders and
#  names, the Milky Way, emission and dark nebulae from all-sky maps, the
#  coordinate grid and a legend. Used by Finder Chart for its "Drawn chart"
#  style and for the sky-chart overlay on survey images.
#
#  Based on the Sky Chart Generator by Jean d'Hooghvorst, contributed to SASpro.
#
#  Data (bundled in setiastro/data/skychart, built by skychart_data_build.py):
#    - HYG star database v4.1 (D. Nash, CC BY-SA 4.0)
#    - OpenNGC and its nebula outlines (M. Verga, CC BY-SA 4.0)
#    - d3-celestial constellations and Milky Way (O. Frohn, BSD-3)
#    - Stellarium "modern_st" constellation figures (GPL-2.0-or-later)
#    - Washington Double Star catalog (USNO)
#    - Finkbeiner 2003 H-alpha and SFD 1998 dust maps (NASA LAMBDA)
#    - Milky Way starlight integrated from Gaia DR3 (ESA/Gaia/DPAC)
#  At run time: SASpro's celestial catalog, and the local Gaia libraries (DR4, or DR3).
# =============================================================================

SKYCHART_VERSION = "2.10.0"
__version__ = SKYCHART_VERSION

import csv
import json
import math
import os
import re
import sqlite3
import sys
import time
from dataclasses import dataclass, field, asdict, replace
from pathlib import Path

import numpy as np

from setiastro.saspro.file_utils import sqlite_uri

from PyQt6.QtCore import (
    Qt, QRectF, QPointF, QSize, QSizeF, QMarginsF, QRect, QTimer, pyqtSignal,
    QCoreApplication, QT_TRANSLATE_NOOP,
)
from PyQt6.QtGui import (
    QPainter, QPainterPath, QPen, QBrush, QColor, QFont, QFontMetricsF,
    QTransform, QPolygonF, QImage, QPicture, QPageSize, QPdfWriter,
)
from PyQt6.QtWidgets import (
    QApplication, QDialog, QVBoxLayout, QHBoxLayout, QGridLayout, QFormLayout,
    QLabel, QPushButton, QLineEdit, QDoubleSpinBox, QComboBox, QCheckBox,
    QTabWidget, QWidget, QTreeWidget, QTreeWidgetItem, QGraphicsView,
    QGraphicsScene, QGraphicsItem, QFileDialog, QMessageBox, QGroupBox,
    QProgressDialog, QSplitter, QFontComboBox, QSpinBox, QHeaderView,
    QListWidget, QListWidgetItem, QDialogButtonBox,
)


def _tr(text: str) -> str:
    return QCoreApplication.translate("SkychartEngine", text)


D2R = math.pi / 180.0
R2D = 180.0 / math.pi

# -----------------------------------------------------------------------------
# Data files
# -----------------------------------------------------------------------------
# All-sky maps (HEALPix NESTED, nside 512, galactic), log10-quantised to uint8.
SKY_MAPS = {"halpha": "halpha_map.npz", "dust": "dust_map.npz"}
# Dark clouds from Dobashi et al. 2011 (PASJ 63, S1) 2MASS A_J, reduced offline to a
# 2' galactic grid for |b| <= 70 by J. d'Hooghvorst. Optional: without it the SFD
# dust map draws the dark nebulae on its own.
DARK_MAP_FILE = "dobashi_dark.npz"
# PixInsight's SkyChartGenerator figures, measured pixel by pixel on its own charts:
# Sky & Telescope (IAU) figures, except these constellations (Hipparcos numbers),
# which PixInsight draws differently (Cepheus and Draco as Stellarium's 'modern'
# culture; the Cygnus neck through eta, chi and phi; 100 Her; the 51-49-xi And arm).
CON_FIGURES_PI = {
    "And": [[677, 3092, 5447, 9640], [113726, 116631, 116805, 116584], [116631, 2912, 3092],
            [2912, 5447, 4436, 3881, 6411, 6999, 7607], [3092, 3031, 3693, 4463]],
    "Cep": [[109492, 112724, 106032, 105199, 109492], [112724, 116727, 106032]],
    "Dra": [[87585, 87833, 85670, 85829, 87585, 94376, 97433, 94648, 89937, 83895, 80331, 78527,
             75458, 68756, 61281, 56211]],
    "Cyg": [[102098, 100453, 102488], [100453, 98110, 97629, 96683, 95947],
            [100453, 97165, 95853, 94779], [95853, 99848, 102098, 103413, 104732, 102488]],
    "Her": [[84379, 84345, 80816, 80170, 80816, 81693, 83207, 81693, 81833, 81126, 79992, 81126,
             81833, 84380, 85112, 87808, 86414, 87808, 85112, 84380, 83207, 84379, 85693, 86974,
             87933, 88794, 88817], [77760, 79101, 79992], [80170, 80463, 81008]],
}
GAIA_CACHE_MAG = 11.5      # all-sky Gaia cache (for wide fields) goes this deep
GAIA_MIN_MAG = 7.0         # Gaia completes the bright catalog from this magnitude


def data_dir() -> Path:
    """Bundled, read-only chart tables (setiastro/data/skychart)."""
    from setiastro.saspro.resources import get_data_path
    return Path(get_data_path("data/skychart"))


def cache_dir() -> Path:
    """Writable folder for caches built on this machine (Gaia bright-star cache,
    online colours). Never the bundled data folder: that is read-only once
    installed."""
    base = None
    try:
        from PyQt6.QtCore import QStandardPaths
        base = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppDataLocation)
    except Exception:
        base = None
    p = Path(base) if base else Path.home() / ".saspro"
    p = p / "skychart_cache"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _gaia_tier_floor(stem: str) -> float:
    """Faintest-first lower bound of a Gaia astrometric tier from its file name:
    gaia_astro_lt15 -> -inf, gaia_astro_150_160 -> 15.0, gaia_astro_gt213 -> 21.3."""
    m = re.match(r"gaia_astro_(\d+)_(\d+)$", stem)
    if m:
        return float(m.group(1)) / 10.0
    m = re.match(r"gaia_astro_gt(\d+)$", stem)
    if m:
        return float(m.group(1)) / 10.0
    return float("-inf")


def gaia_box(ra_lo, ra_hi, dec_lo, dec_hi, gmin, gmax):
    """(ra, dec, G, source_id) arrays from SASpro's local Gaia library.

    One query per declination zone with dec_zone pinned by equality, so the
    (dec_zone, ra) index bounds both columns -- the access pattern
    GaiaAstrometricLibrary.find_stars_in_box documents (a dec_zone BETWEEN walks
    every row of the zone span, measured 500x slower). Tiers that cannot hold a
    star brighter than gmax are skipped: on a G <= 11 chart the deep tiers would
    otherwise be walked for nothing."""
    empty = (np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int64))
    try:
        from setiastro.saspro.gaia_database import get_astro_library
        lib = get_astro_library()
    except Exception:
        return empty
    conns = dict(getattr(lib, "_connections", {}) or {})
    if not conns:
        return empty
    zh = float(getattr(lib, "_zone_height_deg", 1.0) or 1.0)
    z_lo = int(math.floor((max(dec_lo, -90.0) + 90.0) / zh))
    z_hi = int(math.floor((min(dec_hi, 90.0) + 90.0) / zh))
    if (ra_hi - ra_lo) >= 359.9:
        ranges = [(0.0, 360.0)]
    else:
        lo, hi = ra_lo % 360.0, ra_hi % 360.0
        ranges = [(lo, hi)] if lo <= hi else [(lo, 360.0), (0.0, hi)]
    ra, dec, mg, sid = [], [], [], []
    sql = ("SELECT ra, dec, phot_g_mean_mag, source_id FROM stars WHERE dec_zone = ? "
           "AND ra BETWEEN ? AND ? AND phot_g_mean_mag >= ? AND phot_g_mean_mag <= ?")
    for fname, conn in conns.items():
        if _gaia_tier_floor(Path(fname).stem) >= gmax:
            continue
        try:
            for lo, hi in ranges:
                for zone in range(z_lo, z_hi + 1):
                    rows = conn.execute(sql, (zone, lo, hi, gmin, gmax)).fetchall()
                    if rows:
                        a = np.array([r[:3] for r in rows], dtype=np.float64)
                        ra.append(a[:, 0]); dec.append(a[:, 1]); mg.append(a[:, 2])
                        sid.append(np.array([r[3] for r in rows], dtype=np.int64))
        except Exception:
            continue
    if not ra:
        return empty
    ra, dec, mg, sid = np.concatenate(ra), np.concatenate(dec), np.concatenate(mg), np.concatenate(sid)
    sel = (dec >= dec_lo) & (dec <= dec_hi)
    return ra[sel], dec[sel], mg[sel], sid[sel]


def gaia_library_dir():
    """Folder of the local Gaia astrometric library, or None if none installed."""
    try:
        from setiastro.saspro.gaia_database import get_astro_library_dir
        p = Path(get_astro_library_dir())
        if p.is_dir() and any(f for f in p.glob("gaia_astro_*.sqlite") if "neighborhood" not in f.stem):
            return p
    except Exception:
        pass
    return None


# -----------------------------------------------------------------------------
# Catalog loading
# -----------------------------------------------------------------------------
GREEK = {
    "alp": "α", "bet": "β", "gam": "γ", "del": "δ", "eps": "ε",
    "zet": "ζ", "eta": "η", "the": "θ", "iot": "ι", "kap": "κ",
    "lam": "λ", "mu": "μ", "nu": "ν", "xi": "ξ", "omi": "ο",
    "pi": "π", "rho": "ρ", "sig": "σ", "tau": "τ", "ups": "υ",
    "phi": "φ", "chi": "χ", "psi": "ψ", "ome": "ω",
}

# DSO kinds
K_GALAXY, K_GROUP, K_OC, K_GC, K_PN, K_NEB, K_CLNEB, K_RFN, K_DARK, K_ASSOC = range(10)
KIND_NAMES = {
    K_GALAXY: "Galaxy", K_GROUP: "Group of galaxies", K_OC: "Open cluster",
    K_GC: "Globular cluster", K_PN: "Planetary nebula", K_NEB: "Bright nebula",
    K_CLNEB: "Cluster with nebula", K_RFN: "Reflection nebula",
    K_DARK: "Dark nebula", K_ASSOC: "Stellar association",
}


def _kind_label(name: str) -> str:
    """Translated display text for a KIND_NAMES value. The English name stays the
    key everywhere else (DSO_STYLE_DEFAULTS, saved dso_styles); only labels use this."""
    labels = {
        "Galaxy": _tr("Galaxy"), "Group of galaxies": _tr("Group of galaxies"),
        "Open cluster": _tr("Open cluster"), "Globular cluster": _tr("Globular cluster"),
        "Planetary nebula": _tr("Planetary nebula"), "Bright nebula": _tr("Bright nebula"),
        "Cluster with nebula": _tr("Cluster with nebula"),
        "Reflection nebula": _tr("Reflection nebula"), "Dark nebula": _tr("Dark nebula"),
        "Stellar association": _tr("Stellar association"),
    }
    return labels.get(name, name)

_ONGC_KIND = {
    "G": K_GALAXY, "GPair": K_GALAXY, "GTrpl": K_GALAXY, "GGroup": K_GROUP,
    "OCl": K_OC, "GCl": K_GC, "PN": K_PN, "Cl+N": K_CLNEB, "Neb": K_NEB,
    "HII": K_NEB, "EmN": K_NEB, "SNR": K_NEB, "RfN": K_RFN, "DrkN": K_DARK,
    "*Ass": K_ASSOC,
}

# Nebula sizes SASpro supplies where OpenNGC's is not the nebula's own. NGC.csv stays
# verbatim; these apply at load, and only while the OpenNGC row still holds the value
# they replace (with no minor axis), so an upstream correction wins. Nearly all are
# clusters with nebulosity whose one OpenNGC size is the embedded star cluster's (an
# MWSC radius): NGC 6334, a 40' nebula, was an 8.4' object. Source per entry: Lynds'
# LBN dimensions where OpenNGC cross-identifies the object, else SASpro's own
# celestial_catalog.csv (only rows it types as a nebula, and only when larger). Lynds
# pieces over 2 deg are whole complexes and never used (LBN 977, 240'x180', for NGC
# 1980). Where LBN and OpenNGC agree (NGC 1999 2', NGC 7822 20'x4'...) OpenNGC stands.
# name: (OpenNGC MajAx replaced, None = no size, MajAx', MinAx', source)
_DSO_SIZE_FIXES = {
    "IC1275": (None, 10, 10, "SASpro catalog"),
    "IC2944": (7.20, 75, 75, "SASpro catalog"),   # lam Cen Nebula
    "IC2948": (6.00, 60, 60, "SASpro catalog"),
    "NGC1624": (3.00, 5, 5, "LBN"),
    "NGC1977": (10.20, 20, 20, "SASpro catalog"),   # the Running Man Nebula
    "NGC1980": (9.30, 14, 14, "SASpro catalog"),   # Lower Sword
    "NGC2068": (4.50, 8, 8, "SASpro catalog"),
    "NGC2175": (5.40, 40, 30, "LBN"),
    "NGC2264": (11.40, 60, 60, "SASpro catalog"),   # Christmas Tree Cluster
    "NGC2467": (4.20, 8, 7, "LBN"),
    "NGC2579": (3.30, 10, 10, "SASpro catalog"),
    "NGC3324": (4.80, 16, 16, "SASpro catalog"),
    "NGC3603": (3.30, 12, 12, "SASpro catalog"),
    "NGC6334": (8.40, 40, 40, "SASpro catalog"),
    "NGC6357": (3.90, 50, 50, "SASpro catalog"),   # the War and Peace Nebula
    "NGC6618": (12.60, 40, 30, "LBN"),   # Checkmark Nebula
    "NGC6823": (6.00, 40, 30, "LBN"),
    "NGC7129": (2.10, 8, 8, "SASpro catalog"),
}


def _f(s, default=float("nan")):
    try:
        s = s.strip()
        return float(s) if s else default
    except Exception:
        return default


def _lead_mag(s) -> float:
    """'17.1 - 10th bri glxy' -> 17.1; 'Bright' -> NaN."""
    m = re.match(r"\s*(-?\d+(?:\.\d+)?)", s or "")
    return float(m.group(1)) if m else float("nan")


def _sex2deg(s: str) -> float:
    s = s.strip()
    sign = -1.0 if s.startswith("-") else 1.0
    parts = [float(x) for x in re.split(r"[:\s]+", s.lstrip("+-")) if x]
    while len(parts) < 3:
        parts.append(0.0)
    return sign * (parts[0] + parts[1] / 60.0 + parts[2] / 3600.0)


class ChartData:
    """All catalogs, loaded once and cached in memory."""

    def __init__(self, log=print):
        self.log = log
        d = data_dir()
        self._load_stars(d)
        self._load_dsos(d)
        self._load_constellations(d)
        self._load_milkyway(d)
        self._load_outlines(d)
        self._load_saspro_catalog()
        self._load_nebula_names(d)
        self._load_wds(d)
        self._gaia = None
        self._xp_ci = {}          # Gaia source_id -> B-V derived from its XP spectrum
        self._xp_note = False

    # ---- double stars (WDS) ----------------------------------------------
    # double stars worth marking: a small telescope splits them, and the companion
    # is bright enough to be a star of the chart (see ChartRenderer._double_flags)
    DOUBLE_MIN_SEP = 2.5         # arcsec
    DOUBLE_MAG2_MARGIN = 0.5     # companion at most this much fainter than the star limit
    # variable stars worth marking: a change of brightness the eye can follow
    VAR_MIN_AMP = 0.5            # mag (GCVS amplitude)

    def _load_wds(self, d: Path):
        """Primaries of real double stars from the Washington Double Star catalog: a
        companion 0.5-45" away and at most 2 mag fainter (or brighter than mag 7).
        Faint, distant optical companions (Vega, Deneb...) do not count. With the
        separation and the companion's magnitude (`w_sep`, `w_mag2`; None in older
        tables) the chart keeps the pairs worth marking."""
        self.w_ra = self.w_dec = self.w_mag = self.w_sep = self.w_mag2 = None
        try:
            z = np.load(d / "wds_doubles.npz", allow_pickle=False)
            self.w_ra, self.w_dec, self.w_mag = z["ra"], z["dec"], z["mag"]
            if "sep" in z.files and "mag2" in z.files:
                self.w_sep, self.w_mag2 = z["sep"], z["mag2"]
        except Exception as e:
            self.log(f"Double star catalog not used: {e}")

    # ---- stars ---------------------------------------------------------
    def _load_stars(self, d: Path):
        z = np.load(d / "stars_hyg.npz", allow_pickle=False)
        self.s_ra, self.s_dec, self.s_mag, self.s_ci = z["ra"], z["dec"], z["mag"], z["ci"]
        self.s_name, self.s_bayer, self.s_flam = z["name"], z["bayer"], z["flam"]
        self.s_con, self.s_var, self.s_dbl = z["con"], z["var"], z["dbl"]
        self.s_hip, self.s_hd, self.s_varname = z["hip"], z["hd"], z["varname"]
        # the variables marked on the chart: those whose GCVS amplitude is large
        # enough to follow (every catalogued variable when the amplitudes are missing)
        self.s_var_mark = self.s_var
        if "var_amp" in z.files:
            amp = z["var_amp"].astype(np.float32)
            with np.errstate(invalid="ignore"):
                self.s_var_mark = self.s_var & (amp >= self.VAR_MIN_AMP)

    # ---- deep sky --------------------------------------------------------
    def _load_dsos(self, d: Path):
        rows = []
        for fn in ("NGC.csv", "addendum.csv"):
            p = d / fn
            if not p.exists():
                continue
            with open(p, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f, delimiter=";"):
                    kind = _ONGC_KIND.get(r["Type"])
                    if kind is None or not r["RA"] or not r["Dec"]:
                        continue
                    nm = r["Name"].strip()
                    mnum = r.get("M", "").strip()
                    m = re.match(r"^([A-Za-z]+)\s*0*(\d+)\s*(.*)$", nm)
                    pre, num, suf = (m.group(1), m.group(2), m.group(3).strip()) if m else (nm, "", "")
                    if suf and not re.fullmatch(r"[A-Za-z]", suf):
                        continue                      # "NGC1234 NED02" sub-components
                    if mnum:
                        layer, label, key = "Messier", f"M{int(mnum)}", f"M{int(mnum)}"
                    elif pre == "NGC":
                        layer, label, key = "NGC", f"{num}{suf}", f"NGC{num}{suf}"
                    elif pre == "IC":
                        layer, label, key = "IC", f"IC {num}{suf}", f"IC{num}{suf}"
                    else:
                        layer, label, key = "Other", f"{pre} {num}".strip(), f"{pre}{num}"
                    mag = _f(r["V-Mag"])
                    if mag != mag:
                        mag = _f(r["B-Mag"])
                    maj, mnr = _f(r["MajAx"]), _f(r["MinAx"])
                    fix = _DSO_SIZE_FIXES.get(nm)
                    if fix is not None and mnr != mnr and (
                            (fix[0] is None and maj != maj)
                            or (fix[0] is not None and maj == maj and abs(maj - fix[0]) < 0.005)):
                        maj, mnr = float(fix[1]), float(fix[2])
                    if mnr != mnr:
                        mnr = maj
                    alias = [key.upper()]
                    if pre in ("NGC", "IC") and mnum:
                        alias.append(f"{pre}{num}{suf}".upper())
                    for c in re.findall(r"(?:^|,)\s*C\s*0*(\d+)\s*(?=,|$)", r.get("Identifiers", "") or ""):
                        alias.append(f"C{int(c)}")                     # Caldwell number
                    common = r.get("Common names", "").strip()
                    rows.append((layer, label, _sex2deg(r["RA"]) * 15.0, _sex2deg(r["Dec"]), mag,
                                 maj, mnr, _f(r["PosAng"]), kind, common, alias))
        self.dsos = rows
        self.dso_index = {}
        for i, r in enumerate(rows):
            for a in r[10]:
                self.dso_index.setdefault(a, i)
            for c in r[9].split(","):
                c = c.strip().upper()
                if c:
                    self.dso_index.setdefault(c, i)

    def _load_saspro_catalog(self):
        """Optional extra layers from SASpro's bundled celestial_catalog.csv."""
        self.extra = {}
        self.caldwell = {}
        path = None
        try:
            from setiastro.saspro.resources import get_data_path
            path = Path(get_data_path("data/catalogs/celestial_catalog.csv"))
        except Exception:
            path = None
        if path is None or not path.exists():
            return
        want = {"Sharpless": "Sharpless", "LBN": "LBN", "LDN": "LDN", "Abell": "Abell", "PNG": "PNG"}
        cald = []
        try:
            with open(path, newline="", encoding="utf-8", errors="replace") as f:
                for r in csv.DictReader(f):
                    cat = (r.get("Catalog") or "").strip()
                    if cat == "Caldwell":
                        cald.append(r)
                        continue
                    if cat not in want:
                        continue
                    t = (r.get("Type") or "").lower()
                    if cat == "Abell" or "galaxy cluster" in t:
                        kind = K_GROUP
                    elif cat == "PNG" or "planetary" in t or " pn" in " " + t:
                        kind = K_PN
                    elif cat == "LDN" or "dark" in t:
                        kind = K_DARK
                    elif "reflection" in t:
                        kind = K_RFN
                    else:
                        kind = K_NEB
                    if cat == "PNG" and (r.get("Type") or "").strip() not in (
                            "Planetary Nebula", "True PN", "Likely PN"):
                        continue                          # candidates and unknown objects
                    maj = mnr = float("nan")
                    info = (r.get("Info") or "").strip()
                    # the Info column is a size only for nebulae (Abell gives a galaxy count)
                    if cat != "Abell" and re.fullmatch(r"[\d.]+(\s*x\s*[\d.]+)?(\s*arc\s*min)?", info):
                        m = re.findall(r"\d+(?:\.\d+)?", info)
                        maj = float(m[0])
                        mnr = float(m[1]) if len(m) > 1 else maj
                    label = re.sub(r"\s+", " ", (r.get("Name") or "").strip())
                    self.extra.setdefault(cat, []).append(
                        (cat, label, _f(r.get("RA", "")), _f(r.get("Dec", "")), _lead_mag(r.get("Magnitude", "")),
                         maj, mnr, float("nan"), kind, "", []))
        except Exception as e:
            self.log(f"SASpro catalog not loaded: {e}")
        self._load_caldwell(cald)

    _CALDWELL_KIND = {"open cluster": K_OC, "globular cluster": K_GC, "planetary nebula": K_PN,
                      "bright nebula": K_NEB, "supernova remnant": K_NEB, "dark nebula": K_DARK}

    def _load_caldwell(self, rows):
        """Caldwell numbers (SASpro catalog): self.caldwell maps OpenNGC aliases
        ('NGC869') to the number; the objects OpenNGC lacks (C41 Hyades, C99 Coalsack,
        C9 Sh2-155) become rows of their own in self.extra['Caldwell']."""
        self.caldwell = {}
        own = []
        done = set()
        for r in self.dsos:                       # OpenNGC's own identifiers ('C 037')
            for a in r[10]:
                if re.fullmatch(r"C\d+", a):
                    self.caldwell.setdefault(r[10][0], int(a[1:]))
                    done.add(int(a[1:]))
        for r in rows:
            try:
                m = re.match(r"\s*Caldwell\s*0*(\d+)", r.get("Name") or "")
                if not m:
                    continue
                n = int(m.group(1))
                if n in done:
                    continue
                alt = (r.get("Alt Name") or "").strip()
                ids = []
                # 'NGC 869/884', 'NGC 6992/5', 'NGC 2237-9', 'IC 342'
                for pre, a, b in re.findall(r"\b(NGC|IC)\s*(\d+)(?:\s*[/-]\s*(\d+))?", alt):
                    ids.append(f"{pre}{a}")
                    if b:
                        ids.append(f"{pre}{a[:len(a) - len(b)]}{b}" if len(b) < len(a) else f"{pre}{b}")
                hit = False
                for a in ids:
                    if a in self.dso_index:
                        self.caldwell.setdefault(a, n)
                        hit = True
                if hit:
                    continue
                ra, dec = _f(r.get("RA", "")), _f(r.get("Dec", ""))
                t = (r.get("Type") or "").strip().lower()
                info = (r.get("Info") or "").strip()
                sz = [float(v) for v in re.findall(r"\d+(?:\.\d+)?", info)]
                maj = sz[0] if sz else float("nan")
                mnr = sz[1] if len(sz) > 1 else maj
                al = [f"C{n}"] + [canon_id(alt)] if canon_id(alt) else [f"C{n}"]
                self.caldwell[f"C{n}"] = n
                own.append(("Caldwell", f"C{n}", ra, dec, _lead_mag(r.get("Magnitude", "")), maj, mnr,
                            float("nan"), self._CALDWELL_KIND.get(t, K_NEB), "", al))
            except Exception:
                continue
        if own:
            self.extra["Caldwell"] = own

    # ---- names for the nebula shapes of the maps ---------------------------------
    # Bundled VizieR extracts (verbatim TSV):
    #   rcw.tsv      VII/216, RCW southern H-alpha regions (Rodgers, Campbell & Whiteoak 1960)
    #   darkneb.tsv  J/A+A/383/631, dark nebulae of the whole sky merged from 21 catalogs:
    #                Barnard, Lynds, Feitzinger & Stuwe, Hartley et al... (Dutra & Bica 2002)
    _DARK_NAME_PRIO = ("B", "LDN", "Sa", "FeSt", "CB", "LM", "DC", "SDN")

    @staticmethod
    def _tsv_rows(path):
        rows, head = [], None
        for ln in open(path, encoding="utf-8", errors="replace"):
            ln = ln.rstrip("\r\n")
            if not ln or ln.startswith("#"):
                continue
            parts = ln.split("\t")
            if head is None:
                head = [p.strip() for p in parts]
                continue
            if parts[0].startswith("-") or not parts[0].strip() or parts[0].strip() in ("deg", '"h:m:s"'):
                continue
            rows.append({h: (parts[k].strip() if k < len(parts) else "") for k, h in enumerate(head)})
        return rows

    def _load_nebula_names(self, d: Path):
        """RCW and the merged dark nebula catalog: names for the shapes of the
        H-alpha and dust maps (never drawn as layers of their own)."""
        try:
            if (d / "rcw.tsv").exists():
                out = []
                for r in self._tsv_rows(d / "rcw.tsv"):
                    ra, dec = _f(r.get("_RAJ2000", "")), _f(r.get("_DEJ2000", ""))
                    if ra != ra or dec != dec:
                        continue
                    m = re.search(r"\bG(\d+)", r.get("IDs", ""))
                    common = f"Gum {m.group(1)}" if m else ""
                    out.append(("RCW", f"RCW {r.get('RCW', '').strip()}", ra, dec, float("nan"),
                                _f(r.get("MajAxis", "")), _f(r.get("MinAxis", "")), float("nan"),
                                K_NEB, common, []))
                self.extra["RCW"] = out
            if (d / "darkneb.tsv").exists():
                prio = self._DARK_NAME_PRIO

                def rank(n):
                    p = re.match(r"[A-Za-z]+", n)
                    p = p.group(0) if p else ""
                    return prio.index(p) if p in prio else 99

                out = []
                for r in self._tsv_rows(d / "darkneb.tsv"):
                    ra, dec = _f(r.get("_RAJ2000", "")), _f(r.get("_DEJ2000", ""))
                    names = [n.strip() for n in r.get("Names", "").split(",") if n.strip()]
                    if ra != ra or dec != dec or not names:
                        continue
                    label = re.sub(r"^([A-Za-z]+)(\d)", r"\1 \2", min(names, key=rank))
                    out.append(("DarkNeb", label, ra, dec, float("nan"), _f(r.get("MajAxis", "")),
                                _f(r.get("MinAxis", "")), float("nan"), K_DARK, "", names))
                self.extra["DarkNeb"] = out
        except Exception as e:
            self.log(f"Nebula names not loaded: {e}")
        self._load_vdb_ced(d)

    # Cederblad's nebular spectrum: c continuous (reflection), e / E emission lines
    def _load_vdb_ced(self, d: Path):
        """Reflection nebulae of van den Bergh (1966, VII/21) and bright diffuse nebulae
        of Cederblad (1946, VII/231): layers of their own, and names for the shapes."""
        try:
            if (d / "vdb.tsv").exists():
                out = []
                for r in self._tsv_rows(d / "vdb.tsv"):
                    ra, dec = _f(r.get("_RAJ2000", "")), _f(r.get("_DEJ2000", ""))
                    n = r.get("VdB", "").strip()
                    if ra != ra or dec != dec or not n:
                        continue
                    # radii on the blue and red prints; the larger one is the extent
                    rad = [v for v in (_f(r.get("BRadMax", "")), _f(r.get("RRadMax", ""))) if v == v]
                    maj = 2.0 * max(rad) if rad else float("nan")
                    out.append(("vdB", f"vdB {n}", ra, dec, float("nan"), maj, maj, float("nan"),
                                K_RFN, "", [f"VDB{n}"]))
                self.extra["vdB"] = out
            if (d / "ced.tsv").exists():
                out = []
                for r in self._tsv_rows(d / "ced.tsv"):
                    ra, dec = _f(r.get("_RAJ2000", "")), _f(r.get("_DEJ2000", ""))
                    n = r.get("Ced", "").strip()
                    if ra != ra or dec != dec or not n:
                        continue
                    sub = r.get("m_Ced", "").strip()
                    sp = r.get("SpNeb", "").strip().lower()
                    cls = r.get("Class", "").strip()
                    if "e" in sp:
                        kind = K_NEB
                    elif "c" in sp:
                        kind = K_RFN
                    else:
                        kind = K_RFN if cls.startswith("B") else K_NEB
                    al = [f"CED{n}{sub}".upper()]
                    nm = re.sub(r"\s+", " ", r.get("Name", "").strip())
                    cid = canon_id(nm.split("/")[0]) if re.match(r"(NGC|IC)\s*\d", nm) else ""
                    if cid:
                        al.append(cid)
                    common = nm if re.fullmatch(r"[A-Z][a-z]+(?: [A-Za-z]+)*", nm) else ""
                    maj, mnr = _f(r.get("Dim1", "")), _f(r.get("Dim2", ""))
                    out.append(("Ced", f"Ced {n}{sub}", ra, dec, float("nan"), maj,
                                mnr if mnr == mnr else maj, float("nan"), kind, common, al))
                self.extra["Ced"] = out
        except Exception as e:
            self.log(f"vdB / Cederblad not loaded: {e}")

    # ---- constellations --------------------------------------------------
    def _load_constellations(self, d: Path):
        self.con_names, self.con_lines, self.con_bounds = {}, [], []
        j = json.load(open(d / "constellations.json", encoding="utf-8"))
        for ft in j["features"]:
            c = ft["geometry"]["coordinates"]
            pr = ft["properties"]
            cid = ft["id"] if ft["id"] not in self.con_names else ft["id"] + "2"   # Serpens Caput / Cauda
            self.con_names[cid] = (pr.get("name", ft["id"]).replace(" ", " "), float(c[0]), float(c[1]),
                                        int(pr.get("rank", 2) or 2))
        if not self._load_stellarium_lines(d):
            j = json.load(open(d / "constellations.lines.json", encoding="utf-8"))
            for ft in j["features"]:
                for ln in ft["geometry"]["coordinates"]:
                    self.con_lines.append(np.array(ln, dtype=np.float64))
        j = json.load(open(d / "constellations.bounds.json", encoding="utf-8"))
        seen = set()
        self.con_polys = {}
        for ft in j["features"]:
            g = ft["geometry"]
            polys = g["coordinates"] if g["type"] == "Polygon" else [r for p in g["coordinates"] for r in p]
            self.con_polys.setdefault(ft["id"], []).extend(np.array(r, dtype=np.float64) for r in polys)
            for ring in polys:
                a = np.array(ring, dtype=np.float64)
                # split into edges, dropping the ones already drawn by a neighbour
                run = [a[0]]
                for k in range(len(a) - 1):
                    p, q = a[k], a[k + 1]
                    key = tuple(sorted(((round(p[0] % 360, 2), round(p[1], 2)),
                                        (round(q[0] % 360, 2), round(q[1], 2)))))
                    if key in seen:
                        if len(run) > 1:
                            self.con_bounds.append(np.array(run))
                        run = [q]
                    else:
                        seen.add(key)
                        run.append(q)
                if len(run) > 1:
                    self.con_bounds.append(np.array(run))

    def _load_stellarium_lines(self, d: Path) -> bool:
        """Constellation figures of Sky & Telescope (Alan MacRobert), as adopted by the
        IAU charts (Stellarium's 'modern_st' sky culture), given as Hipparcos numbers:
        every line ends exactly on its star."""
        f = d / "stellarium_modern_st.json"
        if not f.exists() or not hasattr(self, "s_hip"):
            return False
        try:
            j = json.load(open(f, encoding="utf-8"))
            pos = {}
            for i in np.nonzero(self.s_hip > 0)[0]:
                h = int(self.s_hip[i])
                if h not in pos or self.s_mag[i] < pos[h][2]:
                    pos[h] = (float(self.s_ra[i]), float(self.s_dec[i]), float(self.s_mag[i]))
            lines, missing = [], 0
            for c in j.get("constellations", []):
                cid = str(c.get("id", "")).split()[-1]
                for poly in CON_FIGURES_PI.get(cid, c.get("lines", [])):
                    pts = []
                    for h in poly:
                        p = pos.get(int(h)) if isinstance(h, (int, float)) else None
                        if p is None:
                            missing += 1
                            if len(pts) > 1:
                                lines.append(np.array(pts))
                            pts = []
                            continue
                        pts.append((p[0], p[1]))
                    if len(pts) > 1:
                        lines.append(np.array(pts))
            if not lines:
                return False
            self.con_lines = lines
            if missing:
                self.log(f"Constellation figures: {missing} stars not found in the catalog")
            return True
        except Exception as e:
            self.log(f"Stellarium constellation figures not used: {e}")
            return False

    def _load_milkyway(self, d: Path):
        self.mw = []
        j = json.load(open(d / "mw.json", encoding="utf-8"))
        feats = sorted(j["features"], key=lambda f: f.get("id", ""))
        for ft in feats:
            rings = []
            g = ft["geometry"]
            polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
            for poly in polys:
                for ring in poly:
                    a = np.array(ring, dtype=np.float64)
                    if len(a) >= 4:
                        rings.append(a)
            self.mw.append(rings)

    # ---- nebula outlines (OpenNGC) ---------------------------------------
    def _load_outlines(self, d: Path):
        """self.outlines: list of dicts(name, key, level, kind, ring=Nx2 ra/dec)."""
        self.outlines = []
        try:
            z = np.load(d / "ngc_outlines.npz", allow_pickle=False)
        except Exception:
            return
        names, levels, starts = z["names"], z["levels"], z["starts"]
        pts = z["pts"].astype(np.float64)
        for i in range(len(names)):
            nm = str(names[i])
            m = re.match(r"^(NGC|IC|M)0*(\d+)([A-Za-z]?)$", nm)
            key = f"{m.group(1)}{m.group(2)}{m.group(3)}".upper() if m else None
            kind = K_NEB
            if key in self.dso_index:
                kind = self.dsos[self.dso_index[key]][8]
            if key == "M45":
                kind = K_RFN
            if kind not in (K_NEB, K_RFN, K_DARK):
                kind = K_NEB
            self.outlines.append(dict(name=nm, key=key, level=int(levels[i]), kind=kind,
                                      ring=pts[starts[i]:starts[i + 1]]))

    # ---- Milky Way: integrated starlight of Gaia DR3 -------------------------
    MW_NSIDE = 128

    def milkyway_map(self, gaia_dir=None, build=False):
        """Integrated G-band starlight of Gaia DR3 (HEALPix NESTED, nside 128, ICRS).

        Bundled, built by J. d'Hooghvorst from SASpro's local Gaia library: the
        Milky Way contour levels are tuned to this file's scale, which depends on
        the tiers it was summed over, so it is carried as-is rather than rebuilt
        from whatever tiers this machine happens to have installed."""
        if getattr(self, "_mw_map", None) is not None:
            return self._mw_map
        try:
            self._mw_map = np.load(data_dir() / "milkyway_gaia.npy").astype(np.float64)
        except Exception as e:
            self.log(f"Milky Way map not loaded: {e}")
            self._mw_map = None
        return self._mw_map

    # ---- all-sky H-alpha and dust maps --------------------------------------
    def sky_map(self, key):
        """HEALPix NESTED (nside 512, galactic) float32 array, or None.

        Stored log10-quantised to uint8 (worst case 2.5%, ~0.01 dex): the chart
        only contours these maps, at 80 R and 0.32 dex."""
        cache = getattr(self, "_maps", None)
        if cache is None:
            cache = self._maps = {}
        if key in cache:
            return cache[key]
        arr = None
        try:
            z = np.load(data_dir() / SKY_MAPS[key], allow_pickle=False)
            lo, hi = float(z["log_lo"]), float(z["log_hi"])
            q = z["q"].astype(np.float32)
            arr = np.power(np.float32(10.0), np.float32(lo) + q * np.float32((hi - lo) / 255.0))
        except Exception as e:
            self.log(f"Sky map {key} not loaded: {e}")
            arr = None
        cache[key] = arr
        return arr

    def dark_map(self):
        """Dark clouds from Dobashi et al. (2011) 2MASS extinction (A_J): excess over
        the local ~1 deg background and over twice the map noise, on a 2' galactic
        grid for |b| <= 70. Returns (uint8 array, meta) or None; without it the SFD
        dust map is used."""
        if hasattr(self, "_dark"):
            return self._dark
        self._dark = None
        f = data_dir() / DARK_MAP_FILE
        if f.exists():
            try:
                with np.load(f, allow_pickle=False) as z:
                    self._dark = (np.ascontiguousarray(z["aj"]), [float(v) for v in z["meta"]])
            except Exception as e:
                self.log(f"Could not read {DARK_MAP_FILE}: {e}")
        return self._dark

    def dark_positions(self):
        """(ra, dec) of every catalogued dark nebula: OpenNGC (Barnard...), LDN and
        the Dutra & Bica merged catalog."""
        if not hasattr(self, "_dark_pos"):
            rows = [r for r in self.dsos if r[8] == K_DARK]
            for c in ("LDN", "DarkNeb"):
                rows += [r for r in self.extra.get(c, []) if r[8] == K_DARK]
            self._dark_pos = (np.array([r[2] for r in rows], dtype=np.float64),
                              np.array([r[3] for r in rows], dtype=np.float64))
        return self._dark_pos

    def _dark_at(self, ra, dec):
        """Dobashi excess (mag) at sky positions, NaN beyond the map."""
        A, (b0, db, l0, dl, step, margin, bmax) = self._dark
        l, b = equ_to_gal(ra, dec)
        l, b = np.degrees(l), np.degrees(b)
        lw = (l + 180.0) % 360.0 - 180.0
        i = np.clip(np.round((b - b0) / db).astype(int), 0, A.shape[0] - 1)
        j = np.clip(np.round((lw - l0) / dl).astype(int), 0, A.shape[1] - 1)
        return np.where(np.abs(b) <= bmax - 0.05, A[i, j] * step - margin, np.nan)

    def dark_artefacts(self):
        """Spurious dark spots of the 2MASS extinction map on bright stars (their halo
        in the near infrared reads as reddening): (ra, dec, radius deg, fill excess).

        Each star brighter than V 4.5 whose map pixel shows an excess is followed
        outwards ring by ring; when the rings fall to the background within a radius
        that its brightness allows, the spot is the star's and is filled with the
        background. A star inside a real, extended cloud never reaches it and keeps
        its cloud."""
        if hasattr(self, "_dark_art"):
            return self._dark_art
        empty = (np.zeros(0),) * 4
        self._dark_art = empty
        if self.dark_map() is None:
            return empty
        try:
            sel = np.nonzero(self.s_mag < 4.5)[0]
            ra, dec, mag = self.s_ra[sel], self.s_dec[sel], self.s_mag[sel]
            c0 = self._dark_at(ra, dec)
            hit = np.nonzero(np.nan_to_num(c0, nan=-9.0) > 0.2)[0]
            ra, dec, mag = ra[hit], dec[hit], mag[hit]
            if not len(ra):
                return empty
            # the largest spot a star of that brightness makes (red giants are brighter
            # in J than V tells: Betelgeuse ~20', Rasalgethi ~14', Propus ~7')
            r_max = np.clip(30.0 * 10.0 ** (-0.12 * mag), 6.0, 32.0) / 60.0
            radii = np.arange(2.0, 33.0, 1.0) / 60.0
            pa = np.radians(np.arange(0.0, 360.0, 15.0))
            # ring points around every star at every radius: (star, radius, angle)
            rra, rdec = sky_offset(ra[:, None, None], dec[:, None, None],
                                   np.degrees(pa)[None, None, :], radii[None, :, None])
            shp = rra.shape
            v = self._dark_at(rra.ravel() % 360.0, rdec.ravel()).reshape(shp)
            ring_max = np.nanmax(np.where(np.isnan(v), -9.0, v), axis=2)
            ring_med = np.nanmedian(np.where(np.isnan(v), 0.0, v), axis=2)
            out = []
            for k in range(len(ra)):
                ok = np.nonzero((ring_max[k] <= 0.15) & (radii <= r_max[k]))[0]
                if not len(ok):
                    continue                          # a real cloud around the star
                j = int(ok[0])
                out.append((ra[k], dec[k], float(radii[j]), float(min(ring_med[k, j], 0.0))))
            if out:
                a = np.array(out, dtype=np.float64)
                self._dark_art = (a[:, 0], a[:, 1], a[:, 2], a[:, 3])
        except Exception as e:
            self.log(f"Dark map star spots not filtered: {e}")
        return self._dark_art

    # ---- Gaia all-sky bright cache ----------------------------------------
    def gaia_bright(self, gaia_dir: Path):
        """(ra, dec, gmag, source_id) of every Gaia star brighter than
        GAIA_CACHE_MAG, read once from SASpro's local astrometric library and
        cached on disk."""
        if self._gaia is not None:
            return self._gaia
        src = gaia_dir / "gaia_astro_lt15.sqlite"
        if not src.exists():
            return None
        # The cache records the file it was read from (size and mtime): the
        # Gaia Local Library's Update swaps a DR4 file in under the same name,
        # and a cache of the DR3 file would otherwise be drawn forever.
        try:
            st = src.stat()
            src_sig = f"{st.st_size}:{st.st_mtime_ns}"
        except OSError:
            return None
        cache = cache_dir() / "gaia_bright_cache.npz"
        if cache.exists():
            try:
                z = np.load(cache, allow_pickle=False)
                if float(z["limit"]) >= GAIA_CACHE_MAG and "sid" in z.files:
                    if "src_sig" in z.files:
                        fresh = str(z["src_sig"]) == src_sig
                    else:
                        # Written before the cache recorded its source, and
                        # every library then was DR3: still good while the
                        # file is DR3.
                        from setiastro.saspro.gaia_release import release_of_connection
                        con = sqlite3.connect(sqlite_uri(src, "mode=ro"), uri=True)
                        try:
                            fresh = release_of_connection(con) == "DR3"
                        finally:
                            con.close()
                    if fresh:
                        self._gaia = (z["ra"], z["dec"], z["mag"], z["sid"])
                        return self._gaia
            except Exception:
                pass
        dlg = None
        if QApplication.instance() is not None:
            dlg = QProgressDialog(_tr("Reading bright stars from the local Gaia library\n"
                                      "(one time only, a few minutes)..."), _tr("Cancel"), 0, 100)
            dlg.setWindowTitle(_tr("Sky Chart"))
            dlg.setWindowModality(Qt.WindowModality.ApplicationModal)
            dlg.setMinimumDuration(0)
            dlg.setValue(0)
        t0 = time.time()
        chunks, ids = [], []
        try:
            con = sqlite3.connect(sqlite_uri(src, "mode=ro"), uri=True)
            # no INDEXED BY: if the index were ever renamed the hint would make
            # the query fail outright, while SQLite picks it up on its own
            total = con.execute("SELECT count(*) FROM stars "
                                "WHERE phot_g_mean_mag < ?", (GAIA_CACHE_MAG,)).fetchone()[0]
            cur = con.execute("SELECT ra, dec, phot_g_mean_mag, source_id FROM stars "
                              "WHERE phot_g_mean_mag < ?", (GAIA_CACHE_MAG,))
            done = 0
            while True:
                rows = cur.fetchmany(5000)
                if not rows:
                    break
                chunks.append(np.array([r[:3] for r in rows], dtype=np.float64))
                ids.append(np.array([r[3] for r in rows], dtype=np.int64))
                done += len(rows)
                if dlg is not None:
                    dlg.setValue(int(99 * done / max(total, 1)))
                    QApplication.processEvents()
                    if dlg.wasCanceled():
                        con.close()
                        return None
            con.close()
        except Exception as e:
            self.log(f"Gaia bright-star cache failed: {e}")
            return None
        finally:
            if dlg is not None:
                dlg.close()
        if not chunks:
            return None
        a = np.concatenate(chunks)
        ra, dec, mag = a[:, 0], a[:, 1], a[:, 2].astype(np.float32)
        sid = np.concatenate(ids)
        try:
            np.savez_compressed(cache, ra=ra, dec=dec, mag=mag, sid=sid,
                                limit=np.float64(GAIA_CACHE_MAG), src_sig=np.array(src_sig))
        except Exception:
            pass
        self.log(f"Gaia: {len(ra)} stars to G = {GAIA_CACHE_MAG} cached in {time.time() - t0:.0f} s")
        self._gaia = (ra, dec, mag, sid)
        return self._gaia

    def catalog_box(self, ra_lo, ra_hi, dec_lo, dec_hi, max_mag):
        """(ra, dec, mag) of HYG + local Gaia stars inside an RA/Dec box."""
        def in_ra(r):
            return (r >= ra_lo) & (r <= ra_hi) if ra_lo <= ra_hi else (r >= ra_lo) | (r <= ra_hi)
        m = in_ra(self.s_ra) & (self.s_dec >= dec_lo) & (self.s_dec <= dec_hi) & (self.s_mag <= max_mag)
        ra, dec, mag = [self.s_ra[m]], [self.s_dec[m]], [self.s_mag[m].astype(np.float64)]
        if (dec_hi - dec_lo) < 15:
            g = gaia_box(ra_lo, ra_hi, dec_lo, dec_hi, 7.0, max_mag)
            ra.append(g[0]); dec.append(g[1]); mag.append(g[2])
        return np.concatenate(ra), np.concatenate(dec), np.concatenate(mag)

    # ---- star colours from the Gaia XP spectral library --------------------
    @staticmethod
    def xp_dir():
        """Folder of SASpro's Gaia XP spectral library, or None if not installed."""
        try:
            from setiastro.saspro.gaia_database import get_library_dir
            c = Path(get_library_dir())
            if c.is_dir() and any(c.glob("gaia_xp_*.sqlite")):
                return c
        except Exception:
            pass
        return None

    @staticmethod
    def _xp_mag_range(stem: str):
        """Magnitude tier of an XP file from its name, or None if unknown.
        gaia_xp_lt8 -> (-9, 8); gaia_xp_8_10 -> (8, 10); gaia_xp_100_105 -> (10, 10.5)."""
        def val(t):
            v = float(t)
            return v / 10.0 if v >= 30 else v
        m = re.match(r"gaia_xp_lt(\d+)$", stem)
        if m:
            return -9.0, val(m.group(1))
        m = re.match(r"gaia_xp_(\d+)_(\d+)$", stem)
        if m:
            return val(m.group(1)), val(m.group(2))
        return None

    def xp_colors(self, sid: np.ndarray, mag: np.ndarray) -> np.ndarray:
        """B-V colour index for Gaia sources, synthesised from their XP spectra
        (343 samples, 336-1020 nm, 2 nm step). NaN where no spectrum exists."""
        out = np.full(len(sid), np.nan)
        xdir = self.xp_dir()
        if xdir is None:
            if not self._xp_note:
                self._xp_note = True
                self.log("Gaia XP spectral library not installed: stars without a B-V "
                         "color index are drawn in neutral grey.")
            return out
        known = self._xp_ci
        todo = []
        for k, v in enumerate(sid.tolist()):
            c = known.get(v)
            if c is None:
                todo.append(k)
            else:
                out[k] = c
        if not todo:
            return out
        todo = np.array(todo, dtype=np.int64)
        from setiastro.saspro.gaia_xp_codec import decode_flux
        t0 = time.time()
        found = 0
        for path in sorted(xdir.glob("gaia_xp_*.sqlite")):
            if not len(todo):
                break
            rng = self._xp_mag_range(path.stem)
            sub = todo
            if rng is not None:        # Gaia G vs. the tier limits: allow some slack
                mm = mag[todo]
                sub = todo[(mm >= rng[0] - 0.3) & (mm <= rng[1] + 0.3)]
            if not len(sub):
                continue
            try:
                con = sqlite3.connect(sqlite_uri(path, "mode=ro"), uri=True)
            except Exception:
                continue
            got_ids, fluxes = [], []
            try:
                # SASpro's astrometric library stores source_id rounded to float64
                # (multiples of 256-1024), while the XP library keeps the exact ids:
                # look within the rounding interval and confirm with the magnitude.
                for k in sub.tolist():
                    v = int(sid[k])
                    m_ = float(mag[k])
                    half = int(np.spacing(float(v))) // 2
                    rows = con.execute("SELECT source_id, phot_g_mean_mag FROM sources "
                                       "WHERE source_id BETWEEN ? AND ?", (v - half, v + half)).fetchall()
                    if not rows:
                        continue
                    best = min(rows, key=lambda r_: abs((r_[1] if r_[1] is not None else m_) - m_))
                    if best[1] is not None and abs(float(best[1]) - m_) > 0.3:
                        continue
                    row = con.execute("SELECT flux_compressed FROM spectra WHERE source_id = ?",
                                      (best[0],)).fetchone()
                    if row is None:
                        continue
                    try:
                        f = decode_flux(row[0])     # DR3 float32 or DR4 XPH1
                    except Exception:
                        continue
                    if len(f) == 343:
                        got_ids.append(v)              # keyed by the id the chart uses
                        fluxes.append(f)
            except Exception as e:
                self.log(f"XP colour query failed on {path.name}: {e}")
            finally:
                con.close()
            if not got_ids:
                continue
            F = np.vstack(fluxes).astype(np.float64)
            # mean flux density in B (400-480 nm) and V (510-590 nm); zero point
            # set so that an A0V (Vega-like) spectrum gives B-V = 0
            fb = F[:, 32:73].mean(axis=1)
            fv = F[:, 87:128].mean(axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                ci = np.where((fb > 0) & (fv > 0), -2.5 * np.log10(fb / fv) + 0.60, np.nan)
            for s_id, c in zip(got_ids, ci.tolist()):
                known[s_id] = c
            found += len(got_ids)
            gs = set(got_ids)
            todo = np.array([k for k in todo.tolist() if int(sid[k]) not in gs], dtype=np.int64)
        for k, v in enumerate(sid.tolist()):
            c = known.get(v)
            if c is not None:
                out[k] = c
        for k in todo.tolist():            # remember the misses too
            known.setdefault(int(sid[k]), float("nan"))
        self.log(f"Gaia XP: colours for {found} stars in {time.time() - t0:.1f} s")
        return out

    # ---- online Gaia colours (BP-RP), cached on disk -----------------------
    # Stars without a local XP spectrum (fainter than the installed XP groups, or no
    # spectrum in Gaia) get their colour from the Gaia archive, fetched per HEALPix
    # level-5 tile (source_id >> 49, 3.4 square degrees) and kept forever in a local
    # cache, so every piece of sky is downloaded once.
    BPRP_SHIFT = 49
    BPRP_URL = "https://gea.esac.esa.int/tap-server/tap/sync"

    def _bprp_con(self):
        import threading
        if not hasattr(self, "_bprp_lock"):
            self._bprp_lock = threading.Lock()
            self._bprp = {}
            self._bprp_tiles = None
            self._bprp_loaded = set()
        con = sqlite3.connect(str(cache_dir() / "gaia_bprp_cache.sqlite"), timeout=30)
        con.execute("CREATE TABLE IF NOT EXISTS tiles (tile INTEGER PRIMARY KEY, maglim REAL)")
        con.execute("CREATE TABLE IF NOT EXISTS col (sid INTEGER PRIMARY KEY, bprp REAL)")
        return con

    @staticmethod
    def bprp_to_bv(x):
        """Gaia BP-RP -> B-V, fitted on the XP-derived B-V of 2535 stars (rms 0.13)."""
        x = np.clip(np.asarray(x, dtype=np.float64), -0.5, 4.0)
        return -0.1275 * x * x + 1.1821 * x - 0.2624

    def _bprp_tile_table(self):
        if getattr(self, "_bprp_tiles", None) is None:
            con = self._bprp_con()
            try:
                self._bprp_tiles = {int(t): float(m) for t, m in con.execute("SELECT tile, maglim FROM tiles")}
            finally:
                con.close()
        return self._bprp_tiles

    def bprp_colors(self, sid) -> np.ndarray:
        """B-V of Gaia stars from the cached online BP-RP (NaN where not cached).
        Ids are compared after float64 rounding, as SASpro's library stores them."""
        sid = np.asarray(sid, dtype=np.int64)
        out = np.full(len(sid), np.nan)
        if not len(sid):
            return out
        self._bprp_tile_table()
        tiles = np.unique(sid >> self.BPRP_SHIFT)
        need = [int(t) for t in tiles if int(t) in self._bprp_tiles and int(t) not in self._bprp_loaded]
        if need:
            con = self._bprp_con()
            try:
                for t in need:
                    a, b = t << self.BPRP_SHIFT, ((t + 1) << self.BPRP_SHIFT) - 1
                    for k, v in con.execute("SELECT sid, bprp FROM col WHERE sid BETWEEN ? AND ?", (a, b)):
                        self._bprp[int(k)] = v
                    self._bprp_loaded.add(t)
            finally:
                con.close()
        get = self._bprp.get
        vals = np.array([get(int(float(int(v))), np.nan) for v in sid.tolist()], dtype=np.float64)
        ok = ~np.isnan(vals)
        out[ok] = self.bprp_to_bv(vals[ok])
        return out

    def bprp_missing(self, sid, mag, min_stars=10):
        """{tile: magnitude needed} for tiles not cached deep enough."""
        sid = np.asarray(sid, dtype=np.int64)
        if not len(sid):
            return {}
        tab = self._bprp_tile_table()
        tiles = sid >> self.BPRP_SHIFT
        out = {}
        for t in np.unique(tiles):
            sel = tiles == t
            if int(sel.sum()) < min_stars:
                continue
            m = float(np.max(np.asarray(mag)[sel])) + 0.15
            if tab.get(int(t), -99.0) < m:
                out[int(t)] = min(m, 17.0)
        return out

    def fetch_bprp(self, want: dict, timeout=30.0) -> int:
        """Download BP-RP for the tiles in `want` ({tile: maglim}). Returns rows stored."""
        import urllib.request
        import urllib.parse
        import csv as _csv
        import io as _io
        if not want:
            return 0
        self._bprp_con().close()
        with self._bprp_lock:
            tab = self._bprp_tile_table()
            want = {t: m for t, m in want.items() if tab.get(t, -99.0) < m}
            if not want:
                return 0
            items = sorted(want.items())
            total = 0
            for a in range(0, len(items), 12):
                part = items[a:a + 12]
                maglim = max(m for _t, m in part)
                cond = " OR ".join(f"source_id BETWEEN {t << self.BPRP_SHIFT} AND "
                                   f"{((t + 1) << self.BPRP_SHIFT) - 1}" for t, _m in part)
                q = (f"SELECT source_id, bp_rp FROM gaiadr3.gaia_source WHERE ({cond}) "
                     f"AND phot_g_mean_mag < {maglim:.2f} AND bp_rp IS NOT NULL")
                body = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL",
                                               "FORMAT": "csv", "QUERY": q}).encode()
                req = urllib.request.Request(self.BPRP_URL, data=body,
                                             headers={"User-Agent": "SASpro-SkyChart"})
                txt = urllib.request.urlopen(req, timeout=timeout).read().decode("utf-8", "replace")
                rows = []
                for r_ in list(_csv.reader(_io.StringIO(txt)))[1:]:
                    try:
                        rows.append((int(float(int(r_[0]))), float(r_[1])))
                    except (ValueError, IndexError):
                        continue
                con = self._bprp_con()
                try:
                    con.executemany("INSERT OR REPLACE INTO col VALUES (?, ?)", rows)
                    con.executemany("INSERT OR REPLACE INTO tiles VALUES (?, ?)", part)
                    con.commit()
                finally:
                    con.close()
                for k, v in rows:
                    self._bprp[k] = v
                for t, m in part:
                    self._bprp_tiles[t] = m
                    self._bprp_loaded.add(t)
                total += len(rows)
            return total

    # ---- name resolution -------------------------------------------------
    def _build_name_index(self):
        """self.names: normalized key -> (ra, dec, title). Built on first search."""
        idx = {}

        def put(key, ra, dec, title, force=False):
            if not key or ra != ra or dec != dec:
                return
            if force or key not in idx:
                idx[key] = (float(ra) % 360.0, float(dec), title)

        def put_name(name, ra, dec, title):
            n = norm_name(name)
            put(n, ra, dec, title)
            s = strip_kind(n)
            if s != n and len(s) >= 3:
                put(s, ra, dec, title)

        # OpenNGC: designations and common names
        for r in self.dsos:
            common = [c.strip() for c in r[9].split(",") if c.strip()]
            title = common[0] if common else r[1]
            for a in r[10]:
                put(canon_id(a), r[2], r[3], title)
            for c in common:
                put_name(c, r[2], r[3], c)
        # SASpro's bundled catalog (Sh2, LBN, LDN, Abell, PN G, Caldwell, Arp...)
        try:
            from setiastro.saspro.resources import get_data_path
            path = Path(get_data_path("data/catalogs/celestial_catalog.csv"))
            with open(path, newline="", encoding="utf-8", errors="replace") as f:
                for r in csv.DictReader(f):
                    ra, dec = _f(r.get("RA", "")), _f(r.get("Dec", ""))
                    nm = re.sub(r"\s+", " ", (r.get("Name") or "").strip())
                    alt = (r.get("Alt Name") or "").strip()
                    title = nm
                    m = re.match(r"^(?:(?:NGC|IC)\s*\d+\s*)?([A-Za-z].*)$", alt)
                    if m and re.search(r"[a-z]{3}", m.group(1)):
                        title = m.group(1).split(",")[0].strip()
                    # designations canon_id has no pattern for ('Dolidze 25',
                    # 'Teutsch 1') still find their row by the plain name
                    put(canon_id(nm) or norm_name(nm), ra, dec, title)
                    for part in re.split(r",", alt):
                        part = part.strip()
                        if not part or part.lower() == "none":
                            continue
                        put(canon_id(part), ra, dec, title)
                        mm = re.match(r"^(?:(?:NGC|IC)\s*\d+\s*)?([A-Za-z][A-Za-z' ?/\-()]+)$", part)
                        if mm and re.search(r"[a-z]{3}", mm.group(1)):
                            for piece in re.split(r"[/(]", mm.group(1)):
                                piece = piece.strip(" )?")
                                if len(piece) >= 4:
                                    put_name(piece, ra, dec, piece)
        except Exception as e:
            self.log(f"SASpro catalog not indexed for search: {e}")
        # name-only and extra catalogs: RCW (with Gum numbers), vdB, Cederblad, dark nebulae
        for cat, rows in self.extra.items():
            for r in rows:
                for a in [r[1]] + list(r[10]):
                    put(canon_id(str(a)), r[2], r[3], str(r[1]))
                for c in str(r[9] or "").split(","):
                    c = c.strip()
                    if c:
                        put(canon_id(c), r[2], r[3], f"{c} ({r[1]})")
        # constellations and named stars
        for cid, (nm, ra, dec, _rk) in self.con_names.items():
            put(norm_name(nm), ra, dec, nm, force=True)
            put(norm_name(cid), ra, dec, nm)
        for i in np.nonzero(self.s_name != "")[0]:
            nm = str(self.s_name[i])
            put(norm_name(nm), self.s_ra[i], self.s_dec[i], nm)
        # popular nicknames that the catalogs above do not carry
        for nick, target in NICKNAMES.items():
            if isinstance(target, tuple):
                ra, dec = target
                put(norm_name(nick), ra, dec, nick, force=True)
            else:
                hit = idx.get(canon_id(target))
                if hit is not None:
                    put(norm_name(nick), hit[0], hit[1], nick, force=True)
                    s = strip_kind(norm_name(nick))
                    if s and len(s) >= 3:
                        put(s, hit[0], hit[1], nick)
        self.names = idx
        self._name_keys = sorted(idx.keys())

    def resolve(self, text: str):
        """Return (ra_deg, dec_deg, title) for an object name, or None."""
        t = text.strip()
        if not t:
            return None
        if getattr(self, "names", None) is None:
            self._build_name_index()
        idx = self.names
        for key in (canon_id(t), norm_name(t), strip_kind(norm_name(t))):
            if key and key in idx:
                return idx[key]
        # partial match on names ("Horsehead" -> "Horsehead Nebula")
        q = strip_kind(norm_name(t))
        if len(q) >= 4:
            starts = [k for k in self._name_keys if k.startswith(q) and not k[:1].isdigit()]
            if starts:
                return idx[min(starts, key=len)]
            inside = [k for k in self._name_keys if q in k and not k[:1].isdigit()]
            if inside:
                return idx[min(inside, key=len)]
        return None

    def search_names(self):
        """Every name the search understands, for suggestions while typing."""
        out = []
        seen = set()

        def add(t):
            if t and t not in seen:
                seen.add(t)
                out.append(t)

        for cid, (nm, _ra, _dec, _rk) in sorted(self.con_names.items(), key=lambda kv: kv[1][0]):
            add(f"{nm} \u2014 constellation")
        for r in self.dsos:
            layer, label = r[0], r[1]
            desig = {"Messier": label.replace("M", "M ", 1), "NGC": f"NGC {label}"}.get(layer, label)
            commons = [c.strip() for c in r[9].split(",") if c.strip()]
            add(f"{desig} \u2014 {commons[0]}" if commons else desig)
            for c in commons:
                add(f"{c} \u2014 {desig}")
        known = {norm_name(t.split(" \u2014 ")[0]) for t in out}
        for nick, target in NICKNAMES.items():
            if norm_name(nick) in known:
                continue
            add(f"{nick.strip()} \u2014 {target}" if isinstance(target, str) else nick.strip())
        names = sorted({str(n) for n in self.s_name if str(n)})
        for nm in names:
            add(f"{nm} \u2014 star")
        cald = {}
        for a, n in getattr(self, "caldwell", {}).items():
            cald.setdefault(n, a)
        for n in sorted(cald):
            a = cald[n]
            a = re.sub(r"^(NGC|IC)", r"\1 ", a)
            add(f"Caldwell {n}" + ("" if a.startswith("C") else f" — {a}"))
        for cat, rows in self.extra.items():
            for r in rows:
                lab = re.sub(r"^SH2-", "Sh2-", r[1])
                lab = re.sub(r"^(LBN|LDN)\s*", r"\1 ", lab)
                add(lab)
        return out

    def _constellation_id(self, text):
        t = text.strip().lower()
        for cid, (nm, _ra, _dec, _rk) in self.con_names.items():
            if t in (nm.lower(), cid.lower()):
                return cid[:3]
        for cid, (nm, _ra, _dec, _rk) in self.con_names.items():
            if nm.lower().startswith(t + " "):                   # "Serpens" -> both parts
                return cid[:3]
        return None

    def constellation_view(self, cid, aspect, projection):
        """Centre and field that frame the whole constellation (its borders)."""
        rings = self.con_polys.get(cid) or []
        if not rings:
            return None
        ra, dec = [], []
        for ring in rings:
            r, d = ChartRenderer._densify(ring, 0.5)
            ra.append(r)
            dec.append(d)
        ra, dec = np.concatenate(ra), np.concatenate(dec)
        v = np.vstack([np.cos(dec * D2R) * np.cos(ra * D2R), np.cos(dec * D2R) * np.sin(ra * D2R),
                       np.sin(dec * D2R)]).mean(axis=1)
        ra0 = math.degrees(math.atan2(v[1], v[0])) % 360.0
        dec0 = math.degrees(math.atan2(v[2], math.hypot(v[0], v[1])))
        kind = projection if projection in _PROJ_TMAX else "Stereographic"
        for _ in range(4):                      # centre on the bounding box of the projection
            pr = Projection(ra0, dec0, kind)
            pr.scale, pr.cx, pr.cy = 1.0, 0.0, 0.0
            x, y, th = pr.project(ra, dec)
            ok = th < pr.tmax
            xc, yc = (x[ok].max() + x[ok].min()) / 2, (y[ok].max() + y[ok].min()) / 2
            r1, d1 = pr.inverse(np.array([xc]), np.array([yc]))
            if r1[0] != r1[0]:
                break
            ra0, dec0 = float(r1[0]), float(d1[0])
        pr = Projection(ra0, dec0, kind)
        pr.scale, pr.cx, pr.cy = 1.0, 0.0, 0.0
        x, y, th = pr.project(ra, dec)
        ex, ey = (x.max() - x.min()) / 2, (y.max() - y.min()) / 2
        hw = max(ex, ey * aspect) * 1.08
        t = float(pr.Rinv(np.array([hw]))[0])
        fov = 2.0 * math.degrees(t) if t == t else _PROJ_FOVMAX.get(kind, 240.0)
        return ra0, dec0, min(max(fov, 1.0), _PROJ_FOVMAX.get(kind, 240.0))

    def view_for(self, text, aspect, projection):
        """(ra, dec, title, fov or None) for a search text, or None."""
        cid = self._constellation_id(text)
        if cid is not None:
            v = self.constellation_view(cid, aspect, projection)
            if v is not None:
                nm = self.con_names[cid][0]
                if (cid + "2") in self.con_names:
                    nm = nm.split(" ")[0]
                return v[0], v[1], nm, v[2]
        r = self.resolve(text)
        if r is None:
            return None
        return r[0], r[1], r[2], None

    def object_size(self, text):
        """Largest dimension of a catalog object in degrees (0 when unknown)."""
        u = canon_id(text)
        i = self.dso_index.get(u) if u else None
        if i is None:
            i = self.dso_index.get(text.strip().upper()) or self.dso_index.get(re.sub(r"\s+", "", text).upper())
        if i is None:                                   # popular names
            nt = norm_name(text)
            for nick, target in NICKNAMES.items():
                if isinstance(target, str) and nt in (norm_name(nick), strip_kind(norm_name(nick))):
                    i = self.dso_index.get(canon_id(target)) or self.dso_index.get(target.upper())
                    break
        if i is None:
            return 0.0
        maj = self.dsos[i][5]
        return float(maj) / 60.0 if maj == maj else 0.0

    def suggestions(self, text: str, n=6):
        import difflib
        if getattr(self, "names", None) is None:
            self._build_name_index()
        q = norm_name(text)
        keys = difflib.get_close_matches(q, self._name_keys, n=n * 3, cutoff=0.72)
        out = []
        for k in keys:
            title = self.names[k][2]
            if title not in out:
                out.append(title)
        return out[:n]

    def constellation_at(self, ra, dec) -> str:
        """Approximate constellation: that of the nearest naked-eye star."""
        m = self.s_mag < 6.5
        ra_s, dec_s = self.s_ra[m] * D2R, self.s_dec[m] * D2R
        c = (math.sin(dec * D2R) * np.sin(dec_s) +
             math.cos(dec * D2R) * np.cos(dec_s) * np.cos(ra_s - ra * D2R))
        cid = str(self.s_con[m][int(np.argmax(c))])
        return self.con_names.get(cid, (cid, 0, 0, 0))[0]


def norm_name(s: str) -> str:
    """'Thor's Helmet' -> 'thorshelmet'; 'Eagle Nebula' -> 'eaglenebula'."""
    s = s.lower().replace("&", "and")
    s = re.sub(r"^the\s+", "", s.strip())
    return re.sub(r"[^a-z0-9+\-]", "", s).replace("-", "")


def strip_kind(n: str) -> str:
    """Remove generic words: 'horseheadnebula' -> 'horsehead'."""
    return re.sub(r"(nebula|nebulae|galaxy|cluster|starcluster|complex|region|nebulosity)$", "", n)


_ID_PATTERNS = [
    (r"(?:messier|m)\s*0*(\d+)", "M{}"),
    (r"ngc\s*0*(\d+)\s*([a-z]?)", "NGC{}{}"),
    (r"ic\s*0*(\d+)\s*([a-z]?)", "IC{}{}"),
    (r"(?:sh\s*2|sharpless\s*2?|sh)\s*0*(\d+)", "SH2-{}"),
    (r"lbn\s*0*(\d+)", "LBN{}"),
    (r"ldn\s*0*(\d+)", "LDN{}"),
    (r"(?:barnard|b)\s*0*(\d+)", "B{}"),
    (r"(?:caldwell|c)\s*0*(\d+)", "C{}"),
    (r"(?:melotte|mel)\s*0*(\d+)", "MEL{}"),
    (r"(?:collinder|cr|cl)\s*0*(\d+)", "CR{}"),
    (r"abell\s*0*(\d+)", "ABELL{}"),
    (r"arp\s*0*(\d+)\s*([a-z]?)", "ARP{}{}"),
    (r"(?:vdb|van\s*den\s*bergh)\s*0*(\d+)", "VDB{}"),
    (r"(?:ced|cederblad)\s*0*(\d+)\s*([a-z]?)", "CED{}{}"),
    (r"rcw\s*0*(\d+)", "RCW{}"),
    (r"gum\s*0*(\d+)", "GUM{}"),
    (r"(?:ugc)\s*0*(\d+)", "UGC{}"),
    (r"(?:pgc)\s*0*(\d+)", "PGC{}"),
    (r"(?:hcg)\s*0*(\d+)", "HCG{}"),
    # celestial_catalog.csv's 2026-12 catalogs (WIMI's id_key reads these too)
    (r"(?:trumpler|tr)\s*0*(\d+)", "TR{}"),
    (r"stock\s*0*(\d+)", "STOCK{}"),
    (r"(?:berkeley|be)\s*0*(\d+)", "BE{}"),
    (r"mbm\s*0*(\d+)", "MBM{}"),
    (r"hh\s*0*(\d+)", "HH{}"),
    (r"wr\s*0*(\d+[a-z]*)", "WR{}"),
]


_NICK_BY_ID = None


def popular_name(layer: str, label: str, common: str) -> str:
    """The popular name to print next to a designation: the catalog's own one, unless it
    is missing or only a radio-source name ('Gem A', 'Cas A'), then a known nickname."""
    global _NICK_BY_ID
    c = common.split(",")[0].strip()
    if c and not re.fullmatch(r"[A-Z][a-z]{2}\s?[A-Z]\d?", c):
        return c
    if _NICK_BY_ID is None:
        _NICK_BY_ID = {}
        for nick, target in NICKNAMES.items():
            if isinstance(target, str):
                _NICK_BY_ID.setdefault(canon_id(target) or target.upper(), nick.strip())
    key = canon_id(f"NGC {label}" if layer == "NGC" and label[:1].isdigit() else label)
    return _NICK_BY_ID.get(key, "") if key else ""


def canon_id(s: str) -> str:
    """Catalog designation in canonical form ('Sh 2-155' -> 'SH2-155'), or ''."""
    t = re.sub(r"[\s\-_.]+", " ", s.strip().lower())
    for pat, fmt in _ID_PATTERNS:
        m = re.fullmatch(pat, t) or re.fullmatch(pat, t.replace(" ", ""))
        if m:
            return fmt.format(*[g.upper() if g else "" for g in m.groups()])
    return ""


# Popular names that OpenNGC / SASpro catalogs do not list (target id or (ra, dec))
NICKNAMES = {
    "Heart Nebula": "IC1805", "Soul Nebula": "IC1848", "Embryo Nebula": "IC1848",
    "Fish Head Nebula": "IC1795", "Rosette Nebula": "NGC2237", "Pacman Nebula": "NGC281",
    "Elephant's Trunk Nebula": "IC1396", "Elephant Trunk Nebula": "IC1396", "Trifid Nebula": "M20", "Dumbbell Nebula": "M27",
    "Little Dumbbell Nebula": "M76", "Cat's Eye Nebula": "NGC6543", "Wizard Nebula": "NGC7380",
    "Tadpoles Nebula": "IC410", "Flaming Star Nebula": "IC405", "Jellyfish Nebula": "IC443",
    "Medusa Nebula": (112.2613, 13.2467), "Thor's Helmet": "NGC2359", "Seagull Nebula": "IC2177",
    "Running Chicken Nebula": "IC2944", "Carina Nebula": "NGC3372", "Eta Carinae Nebula": "NGC3372",
    "Cone Nebula": "NGC2264", "Christmas Tree Cluster": "NGC2264", "Fox Fur Nebula": "SH2-273",
    "Whirlpool Galaxy": "M51", "Simeis 147": "SH2-240", "Spaghetti Nebula": "SH2-240",
    "Barnard's Loop": "SH2-276", "Bow-Tie Nebula": "NGC40", "Ghost of Cassiopeia": "IC63",
    "Witch Head Nebula": "IC2118", "Horsehead Nebula": "B33", "Cave Nebula": "SH2-155",
    "Bubble Nebula": "NGC7635", "California Nebula": "NGC1499", "North America Nebula": "NGC7000",
    "Pelican Nebula": "IC5070", "Veil Nebula": "NGC6992", "Eastern Veil Nebula": "NGC6992",
    "Western Veil Nebula": "NGC6960", "Witch's Broom Nebula": "NGC6960",
    "Pickering's Triangle": "NGC6979", "Crescent Nebula": "NGC6888", "Iris Nebula": "NGC7023",
    "Cocoon Nebula": "IC5146", "Lagoon Nebula": "M8", "Eagle Nebula": "M16",
    "Pillars of Creation": "M16", "Omega Nebula": "M17", "Swan Nebula": "M17",
    "Orion Nebula": "M42", "Great Orion Nebula": "M42", "Running Man Nebula": "NGC1977",
    "Flame Nebula": "NGC2024", "Monkey Head Nebula": "NGC2174", "Crab Nebula": "M1",
    "Helix Nebula": "NGC7293", "Ring Nebula": "M57", "Owl Nebula": "M97",
    "Eskimo Nebula": "NGC2392", "Clown Face Nebula": "NGC2392", "Ghost of Jupiter": "NGC3242",
    "Saturn Nebula": "NGC7009", "Blue Snowball Nebula": "NGC7662", "Double Cluster": "NGC869",
    "Pleiades": "M45", "Seven Sisters": "M45", "Hyades": "C41", "Beehive Cluster": "M44",
    "Andromeda Galaxy": "M31", "Triangulum Galaxy": "M33", "Bode's Galaxy": "M81",
    "Cigar Galaxy": "M82", "Sombrero Galaxy": "M104", "Pinwheel Galaxy": "M101",
    "Sunflower Galaxy": "M63", "Black Eye Galaxy": "M64", "Needle Galaxy": "NGC4565",
    "Sculptor Galaxy": "NGC253", "Silver Dollar Galaxy": "NGC253", "Centaurus A": "NGC5128",
    "Statue of Liberty Nebula": "NGC3576", "Prawn Nebula": "IC4628", "Cat's Paw Nebula": "NGC6334",
    "War and Peace Nebula": "NGC6357", "Lobster Nebula": "NGC6357", "Rho Ophiuchi": "IC4604",
    "Blue Horsehead Nebula": "IC4592", "Squid Nebula": (317.95, 59.98), "Lion Nebula": "SH2-132",
    "Spider Nebula": "IC417", "Fly Nebula": "NGC1931", "Dolphin Nebula": "SH2-308",
    "Angelfish Nebula": "SH2-264", "Lambda Orionis Ring": "SH2-264", "Gamma Cygni Nebula": "IC1318",
    "Butterfly Nebula": "IC1318", "Sadr Region": "IC1318", "Wolf's Cave": "LDN1622",
    "Boogeyman Nebula": "LDN1622", "Dark Shark Nebula": "LDN1235",
    "Snake Nebula": (260.875, -23.633), "Pipe Nebula ": (263.25, -25.97), "Coalsack": "C99", "Leo Triplet": "M66", "Markarian's Chain": "M86",
    "Wild Duck Cluster": "M11", "Hercules Cluster": "M13", "Omega Centauri": "NGC5139",
    "47 Tucanae": "NGC104", "Large Magellanic Cloud": (80.894, -69.756),
    "Small Magellanic Cloud": (13.187, -72.829), "Tarantula Nebula": "NGC2070",
    "Shrimp Nebula": "IC4628", "Heart and Soul": "IC1805", "Bat Nebula": "NGC6995",
    "Fireworks Galaxy": "NGC6946", "Stephan's Quintet": "NGC7317", "Sharpless 2-155": "SH2-155",
}


# cds.unistra.fr currently redirects Sesame to a mirror that does not answer,
# so the Harvard mirrors go first; CDS is kept as the last resort.
_DATA = None


def get_data(log=print) -> ChartData:
    global _DATA
    if _DATA is None:
        _DATA = ChartData(log)
    return _DATA


# -----------------------------------------------------------------------------
# Projection (all azimuthal: only the radial function differs)
# -----------------------------------------------------------------------------
PROJECTIONS = ["Stereographic", "Gnomonic", "Orthographic", "Azimuthal equidistant", "Lambert equal-area"]
_PROJ_TMAX = {"Stereographic": 150.0, "Gnomonic": 75.0, "Orthographic": 85.0,
              "Azimuthal equidistant": 172.0, "Lambert equal-area": 168.0}
_PROJ_FOVMAX = {"Stereographic": 240.0, "Gnomonic": 120.0, "Orthographic": 160.0,
                "Azimuthal equidistant": 300.0, "Lambert equal-area": 300.0}


class Projection:
    def __init__(self, ra0, dec0, kind="Stereographic", rotation=0.0, mirrored=False):
        self.ra0, self.dec0 = ra0 * D2R, dec0 * D2R
        self.kind = kind if kind in _PROJ_TMAX else "Stereographic"
        self.tmax = _PROJ_TMAX[self.kind] * D2R
        self.rot = rotation * D2R
        self.mir = bool(mirrored)
        self.scale = 1.0
        self.cx = self.cy = 0.0
        self._rmax = float(self._R0(np.array([self.tmax]))[0])
        e = 1e-5
        self._slope = float((self._R0(np.array([self.tmax]))[0] - self._R0(np.array([self.tmax - e]))[0]) / e)

    def _R0(self, t):
        k = self.kind
        if k == "Gnomonic":
            return np.tan(t)
        if k == "Orthographic":
            return np.sin(t)
        if k == "Azimuthal equidistant":
            return t
        if k == "Lambert equal-area":
            return 2.0 * np.sin(t / 2.0)
        return 2.0 * np.tan(t / 2.0)

    def R(self, t):
        """Radial function, continued linearly beyond tmax so that the mapping
        stays monotonic (keeps polygon topology for far-away geometry)."""
        t = np.asarray(t, dtype=np.float64)
        tc = np.minimum(t, self.tmax)
        return self._R0(tc) + self._slope * (t - tc)

    def Rinv(self, r):
        r = np.asarray(r, dtype=np.float64)
        k = self.kind
        with np.errstate(invalid="ignore"):
            if k == "Gnomonic":
                t = np.arctan(r)
            elif k == "Orthographic":
                t = np.arcsin(np.clip(r, -1, 1))
            elif k == "Azimuthal equidistant":
                t = r
            elif k == "Lambert equal-area":
                t = 2.0 * np.arcsin(np.clip(r / 2.0, -1, 1))
            else:
                t = 2.0 * np.arctan(r / 2.0)
        return np.where(r > self._rmax, np.nan, t)

    def fit(self, fov_deg, width_mm, cx, cy):
        self.scale = (width_mm / 2.0) / float(self._R0(np.array([fov_deg / 2.0 * D2R]))[0])
        self.cx, self.cy = cx, cy

    @property
    def mm_per_deg(self):
        return self.scale * D2R

    def project(self, ra_deg, dec_deg):
        """-> x_mm, y_mm, theta(rad)"""
        a = np.asarray(ra_deg, dtype=np.float64) * D2R
        d = np.asarray(dec_deg, dtype=np.float64) * D2R
        da = a - self.ra0
        sd, cd = np.sin(d), np.cos(d)
        s0, c0 = math.sin(self.dec0), math.cos(self.dec0)
        cda = np.cos(da)
        cost = s0 * sd + c0 * cd * cda
        xe = cd * np.sin(da)
        yn = c0 * sd - s0 * cd * cda
        h = np.hypot(xe, yn)
        theta = np.arctan2(h, cost)
        hs = np.where(h > 1e-15, h, 1.0)
        r = self.R(theta)
        X = (r * xe / hs) * (1.0 if self.mir else -1.0)
        Y = r * yn / hs
        cr, sr = math.cos(self.rot), math.sin(self.rot)
        Xr = X * cr - Y * sr
        Yr = X * sr + Y * cr
        return self.cx + self.scale * Xr, self.cy - self.scale * Yr, theta

    def inverse(self, x_mm, y_mm):
        """-> ra_deg, dec_deg (nan outside the projection domain)"""
        Xr = (np.asarray(x_mm, dtype=np.float64) - self.cx) / self.scale
        Yr = -(np.asarray(y_mm, dtype=np.float64) - self.cy) / self.scale
        cr, sr = math.cos(self.rot), math.sin(self.rot)
        X = Xr * cr + Yr * sr
        Y = -Xr * sr + Yr * cr
        r = np.hypot(X, Y)
        t = self.Rinv(r)
        rs = np.where(r > 1e-15, r, 1.0)
        ue = (X / rs) * (1.0 if self.mir else -1.0)
        un = Y / rs
        s0, c0 = math.sin(self.dec0), math.cos(self.dec0)
        st, ct = np.sin(t), np.cos(t)
        dec = np.arcsin(np.clip(ct * s0 + st * c0 * un, -1, 1))
        da = np.arctan2(st * ue, ct * c0 - st * s0 * un)
        return np.mod((self.ra0 + da) * R2D, 360.0), dec * R2D


def sky_offset(ra, dec, pa_deg, dist_deg):
    """Destination point from (ra,dec) at position angle pa (N through E)."""
    a, d = np.asarray(ra) * D2R, np.asarray(dec) * D2R
    pa, s = np.asarray(pa_deg) * D2R, np.asarray(dist_deg) * D2R
    d1 = np.arcsin(np.clip(np.sin(d) * np.cos(s) + np.cos(d) * np.sin(s) * np.cos(pa), -1, 1))
    a1 = a + np.arctan2(np.sin(pa) * np.sin(s) * np.cos(d), np.cos(s) - np.sin(d) * np.sin(d1))
    return a1 * R2D, d1 * R2D


# -----------------------------------------------------------------------------
# Geometry helpers
# -----------------------------------------------------------------------------
def clip_ring_rect(pts: np.ndarray, x0, y0, x1, y1) -> np.ndarray:
    """Sutherland-Hodgman clipping of a closed ring (Nx2) against a rectangle."""
    for axis, val, keep_ge in ((0, x0, True), (0, x1, False), (1, y0, True), (1, y1, False)):
        n = len(pts)
        if n < 3:
            return pts[:0]
        c = pts[:, axis]
        inside = (c >= val) if keep_ge else (c <= val)
        if inside.all():
            continue
        if not inside.any():
            return pts[:0]
        nxt = np.roll(pts, -1, axis=0)
        in_n = np.roll(inside, -1)
        cross = inside != in_n
        idx = np.arange(n)
        denom = (nxt[:, axis] - c)
        denom = np.where(np.abs(denom) < 1e-300, 1e-300, denom)
        t = (val - c) / denom
        inter = pts + (nxt - pts) * t[:, None]
        inter[:, axis] = val
        keys = np.concatenate([2 * idx[inside], 2 * idx[cross] + 1])
        allp = np.concatenate([pts[inside], inter[cross]])
        pts = allp[np.argsort(keys, kind="stable")]
    return pts


def _spread_bits(v):
    v = v.astype(np.int64)
    v = (v | (v << 8)) & 0x00FF00FF
    v = (v | (v << 4)) & 0x0F0F0F0F
    v = (v | (v << 2)) & 0x33333333
    v = (v | (v << 1)) & 0x55555555
    return v


def healpix_nest(nside, lon_rad, lat_rad):
    """HEALPix NESTED pixel index of (lon, lat) in radians (no healpy needed)."""
    z = np.sin(lat_rad)
    za = np.abs(z)
    tt = np.mod(lon_rad, 2.0 * np.pi) / (0.5 * np.pi)          # [0, 4)
    face = np.zeros(z.shape, dtype=np.int64)
    ix = np.zeros(z.shape, dtype=np.int64)
    iy = np.zeros(z.shape, dtype=np.int64)
    eq = za <= 2.0 / 3.0
    # equatorial belt
    t1 = nside * (0.5 + tt[eq])
    t2 = nside * z[eq] * 0.75
    jp = (t1 - t2).astype(np.int64)
    jm = (t1 + t2).astype(np.int64)
    ifp, ifm = jp // nside, jm // nside
    f = np.where(ifp == ifm, ifp | 4, np.where(ifp < ifm, ifp, ifm + 8))
    face[eq] = f
    ix[eq] = jm & (nside - 1)
    iy[eq] = nside - (jp & (nside - 1)) - 1
    # polar caps
    pc = ~eq
    ntt = np.minimum(3, tt[pc].astype(np.int64))
    tp = tt[pc] - ntt
    tmp = nside * np.sqrt(3.0 * (1.0 - za[pc]))
    jp = np.minimum((tp * tmp).astype(np.int64), nside - 1)
    jm = np.minimum(((1.0 - tp) * tmp).astype(np.int64), nside - 1)
    north = z[pc] >= 0
    face[pc] = np.where(north, ntt, ntt + 8)
    ix[pc] = np.where(north, nside - jm - 1, jp)
    iy[pc] = np.where(north, nside - jp - 1, jm)
    return face * nside * nside + _spread_bits(ix) + (_spread_bits(iy) << 1)


# equatorial (ICRS) -> galactic rotation (transpose of galactic -> equatorial)
_EQ2GAL = np.array([[-0.0548755604, +0.4941094279, -0.8676661490],
                    [-0.8734370902, -0.4448296300, -0.1980763734],
                    [-0.4838350155, +0.7469822445, +0.4559837762]]).T


def equ_to_gal(ra_deg, dec_deg):
    a, d = np.asarray(ra_deg) * D2R, np.asarray(dec_deg) * D2R
    v = np.vstack([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)])
    g = _EQ2GAL @ v
    return np.arctan2(g[1], g[0]), np.arcsin(np.clip(g[2], -1, 1))


def winding_number(px, py, rings) -> int:
    """Winding number of a set of rings (list of Nx2 arrays) around a point."""
    wn = 0
    for r in rings:
        x, y = r[:, 0], r[:, 1]
        xn, yn = np.roll(x, -1), np.roll(y, -1)
        up = (y <= py) & (yn > py)
        dn = (y > py) & (yn <= py)
        if not (up.any() or dn.any()):
            continue
        cross = (xn - x) * (py - y) - (px - x) * (yn - y)
        wn += int(np.count_nonzero(up & (cross > 0))) - int(np.count_nonzero(dn & (cross < 0)))
    return wn


def _clip_seg(xa, ya, xb, yb, x0, y0, x1, y1):
    """Liang-Barsky. Returns (xa,ya,xb,yb, ta, tb) clipped or None."""
    dx, dy = xb - xa, yb - ya
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, xa - x0), (dx, x1 - xa), (-dy, ya - y0), (dy, y1 - ya)):
        if p == 0:
            if q < 0:
                return None
        else:
            t = q / p
            if p < 0:
                if t > t1:
                    return None
                if t > t0:
                    t0 = t
            else:
                if t < t0:
                    return None
                if t < t1:
                    t1 = t
    return xa + t0 * dx, ya + t0 * dy, xa + t1 * dx, ya + t1 * dy, t0, t1


def polyline_path(x, y, ok, rect, crossings=None, tag=None):
    """Build a QPainterPath of a polyline clipped to rect=(x0,y0,x1,y1).
    `ok` flags usable vertices. Edge crossings are appended to `crossings`
    as (tag, x, y)."""
    x0, y0, x1, y1 = rect
    path = QPainterPath()
    n = len(x)
    if n < 2:
        return path
    a, b = slice(0, n - 1), slice(1, n)
    cand = ok[a] & ok[b] & ~(((x[a] < x0) & (x[b] < x0)) | ((x[a] > x1) & (x[b] > x1)) |
                             ((y[a] < y0) & (y[b] < y0)) | ((y[a] > y1) & (y[b] > y1)))
    last = None
    for i in np.nonzero(cand)[0]:
        c = _clip_seg(float(x[i]), float(y[i]), float(x[i + 1]), float(y[i + 1]), x0, y0, x1, y1)
        if c is None:
            continue
        xa, ya, xb, yb, ta, tb = c
        if last is None or abs(last[0] - xa) > 1e-6 or abs(last[1] - ya) > 1e-6:
            path.moveTo(xa, ya)
        path.lineTo(xb, yb)
        last = (xb, yb)
        if crossings is not None:
            if ta > 0.0:
                crossings.append((tag, xa, ya))
            if tb < 1.0:
                crossings.append((tag, xb, yb))
    return path


# -----------------------------------------------------------------------------
# Text engine: text as scalable outlines (or real text when requested)
# -----------------------------------------------------------------------------
class TextEngine:
    EM = 100.0

    def __init__(self, family: str, as_paths: bool = True):
        self.family = family
        self.as_paths = as_paths
        self._fonts, self._cache = {}, {}

    def _font(self, bold, italic):
        k = (bold, italic)
        f = self._fonts.get(k)
        if f is None:
            f = QFont(self.family)
            f.setPixelSize(int(self.EM))
            f.setBold(bold)
            f.setItalic(italic)
            f.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
            self._fonts[k] = (f, QFontMetricsF(f))
            f = self._fonts[k]
        return f

    def _piece(self, text, bold, italic):
        k = (text, bold, italic)
        v = self._cache.get(k)
        if v is None:
            f, fm = self._font(bold, italic)
            p = QPainterPath()
            p.addText(0.0, 0.0, f, text)
            v = (p, fm.horizontalAdvance(text))
            self._cache[k] = v
        return v

    @staticmethod
    def _runs(text):
        return text if isinstance(text, (list, tuple)) else [(text, False)]

    def width(self, text, size, bold=False, italic=False):
        w = 0.0
        for s, sup in self._runs(text):
            w += self._piece(s, bold, italic)[1] * (0.62 if sup else 1.0)
        return w * size / self.EM

    def draw(self, p: QPainter, x, y, text, size, color, bold=False, italic=False,
             halo=None, halo_w=0.5, align="l"):
        """Draw text with baseline-left at (x, y). `text` may be a list of
        (string, superscript) runs. `size` is the em height in mm."""
        runs = self._runs(text)
        if align != "l":
            w = self.width(runs, size, bold, italic)
            x -= w / 2.0 if align == "c" else w
        k = size / self.EM
        full = QPainterPath()
        segs = []
        cx = x
        for s, sup in runs:
            pp, adv = self._piece(s, bold, italic)
            kk = k * (0.62 if sup else 1.0)
            yy = y - (0.36 * size if sup else 0.0)
            tr = QTransform().translate(cx, yy).scale(kk, kk)
            segs.append((s, cx, yy, kk))
            full.addPath(tr.map(pp))
            cx += adv * kk
        if halo is not None:
            pen = QPen(QColor(halo), halo_w)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            p.strokePath(full, pen)
        if self.as_paths:
            p.fillPath(full, QBrush(QColor(color)))
        else:
            f, _ = self._font(bold, italic)
            p.setPen(QPen(QColor(color)))
            p.setFont(f)
            for s, sx, sy, kk in segs:
                p.save()
                p.translate(sx, sy)
                p.scale(kk, kk)
                p.drawText(QPointF(0.0, 0.0), s)
                p.restore()


# -----------------------------------------------------------------------------
# Label placement
# -----------------------------------------------------------------------------
class Placer:
    def __init__(self, rect, cell=6.0):
        self.rect = rect
        self.cell = cell
        self.grid = {}
        self.marks = None        # (cKDTree, radii, owners) of every star and symbol

    def set_marks(self, xs, ys, rs, owners):
        try:
            from scipy.spatial import cKDTree
            if len(xs):
                self.marks = (cKDTree(np.column_stack([xs, ys])), np.asarray(rs, float), owners)
        except Exception:
            self.marks = None

    def seg_near_mark(self, ax, ay, bx, by, owner, clear=0.25):
        """Does the segment pass over (or right next to) a star or symbol other than
        the owner's? A leader line must never seem to point at a neighbour."""
        if self.marks is None:
            return False
        tree, rs, owners = self.marks
        L = math.hypot(bx - ax, by - ay)
        n = max(2, int(L / 0.15) + 1)
        t = np.linspace(0.0, 1.0, n)
        pts = np.column_stack([ax + (bx - ax) * t, ay + (by - ay) * t])
        rmax = float(rs.max()) + clear if len(rs) else clear
        for js in tree.query_ball_point(pts, rmax):
            for j in js:
                if owners[j] == owner:
                    continue
                dd = np.hypot(pts[:, 0] - tree.data[j, 0], pts[:, 1] - tree.data[j, 1])
                if rs[j] < 0.3:
                    # faint stars only matter near the object, where they could be
                    # taken for the target; further out the line may cross them
                    dd = dd[t * L < 1.5]
                if len(dd) and np.min(dd) < rs[j] + clear:
                    return True
        return False

    def _cells(self, r):
        c = self.cell
        for i in range(int(r[0] // c), int(r[2] // c) + 1):
            for j in range(int(r[1] // c), int(r[3] // c) + 1):
                yield (i, j)

    def add(self, r, owner=None, hard=True):
        item = (r, owner, hard)
        for k in self._cells(r):
            self.grid.setdefault(k, []).append(item)

    def hits(self, r, owner):
        hard = soft = False
        for k in self._cells(r):
            for (o, own, hd) in self.grid.get(k, ()):
                if own is not None and own == owner:
                    continue
                if o[0] < r[2] and o[2] > r[0] and o[1] < r[3] and o[3] > r[1]:
                    if hd:
                        return True, soft
                    soft = True
        return hard, soft

    def place(self, x, y, rad, w, h, owner, must=False, gap=0.35):
        """Find a free spot for a w*h label around a symbol of radius `rad`.
        Returns baseline-left (lx, ly) or None."""
        d = 0.72 * rad + gap
        cands = (
            (x + rad + gap, y + h / 2),
            (x + d, y - d),
            (x + d, y + d + h),
            (x - rad - gap - w, y + h / 2),
            (x - d - w, y - d),
            (x - d - w, y + d + h),
            (x - w / 2, y - rad - gap),
            (x - w / 2, y + rad + gap + h),
        )
        x0, y0, x1, y1 = self.rect
        fallback = None
        for lx, ly in cands:
            r = (lx - 0.2, ly - h - 0.2, lx + w + 0.2, ly + 0.25)
            if r[0] < x0 or r[1] < y0 or r[2] > x1 or r[3] > y1:
                continue
            hard, soft = self.hits(r, owner)
            if hard:
                continue
            if not soft:
                self.add(r, None, True)
                return lx, ly
            if fallback is None:
                fallback = (lx, ly, r)
        if must and fallback is not None:
            self.add(fallback[2], None, True)
            return fallback[0], fallback[1]
        return None

    def seg_hits(self, ax, ay, bx, by, owner):
        """Does the segment a-b cross any obstacle (other than the owner's)?"""
        c = self.cell
        seen = set()
        for k in self._cells((min(ax, bx), min(ay, by), max(ax, bx), max(ay, by))):
            for item in self.grid.get(k, ()):
                if id(item) in seen:
                    continue
                seen.add(id(item))
                o, own, _hd = item
                if own is not None and own == owner:
                    continue
                # Liang-Barsky clip of the segment against the box
                t0, t1 = 0.0, 1.0
                dx, dy = bx - ax, by - ay
                ok = True
                for pp, qq in ((-dx, ax - o[0]), (dx, o[2] - ax), (-dy, ay - o[1]), (dy, o[3] - ay)):
                    if abs(pp) < 1e-12:
                        if qq < 0:
                            ok = False
                            break
                    else:
                        t = qq / pp
                        if pp < 0:
                            t0 = max(t0, t)
                        else:
                            t1 = min(t1, t)
                        if t0 > t1:
                            ok = False
                            break
                if ok:
                    return True
        return False

    def add_segment(self, ax, ay, bx, by, owner=None, width=0.3):
        """Register a leader line so that later labels and lines keep off it."""
        n = max(1, int(math.hypot(bx - ax, by - ay) / 1.0))
        for i in range(n):
            t0, t1 = i / n, (i + 1) / n
            xa, ya = ax + (bx - ax) * t0, ay + (by - ay) * t0
            xb, yb = ax + (bx - ax) * t1, ay + (by - ay) * t1
            self.add((min(xa, xb) - width, min(ya, yb) - width,
                      max(xa, xb) + width, max(ya, yb) + width), owner, True)

    def place_far(self, x, y, rad, w, h, owner, dists=(2.2, 3.5, 5.0, 7.0, 9.5), edge=0.15):
        """Label away from a crowded object, joined to it by a leader line.
        Returns (lx, ly, ax, ay, sx, sy): label baseline-left, the end of the line on
        the label and its start on the object, or None. The line takes the shortest
        free path: it never crosses another label, star or object, so that it is
        always clear which object it points to."""
        x0, y0, x1, y1 = self.rect
        gap = 0.35
        for dd in dists:
            best = None
            for k in range(16):
                a = math.radians(k * 22.5)
                ca, sa = math.cos(a), math.sin(a)
                L = rad + dd
                ax, ay = x + L * ca, y - L * sa          # end of the line, on the label
                # the label touches that point with the middle of its nearest side
                if ca > 0.38:
                    lx, ly = ax + gap, ay + h / 2
                elif ca < -0.38:
                    lx, ly = ax - gap - w, ay + h / 2
                elif sa > 0:
                    lx, ly = ax - w / 2, ay - gap
                else:
                    lx, ly = ax - w / 2, ay + gap + h
                r = (lx - 0.2, ly - h - 0.2, lx + w + 0.2, ly + 0.25)
                if r[0] < x0 or r[1] < y0 or r[2] > x1 or r[3] > y1:
                    continue
                hard, soft = self.hits(r, owner)
                if hard or soft:
                    continue
                sx, sy = x + (rad + edge) * ca, y - (rad + edge) * sa
                if self.seg_hits(sx, sy, ax, ay, owner) or self.seg_near_mark(sx, sy, ax, ay, owner):
                    continue
                # prefer the right, then the diagonals: the usual chart reading order
                score = (0 if ca > 0.38 else 1) + 0.1 * (k % 2)
                if best is None or score < best[0]:
                    best = (score, lx, ly, ax, ay, sx, sy, r)
            if best is not None:
                _, lx, ly, ax, ay, sx, sy, r = best
                self.add(r, None, True)
                self.add_segment(sx, sy, ax, ay)
                return lx, ly, ax, ay, sx, sy
        return None


# -----------------------------------------------------------------------------
# Parameters
# -----------------------------------------------------------------------------
PAGE_FORMATS = {
    "A5 (148 x 210 mm)": (148.0, 210.0), "A4 (210 x 297 mm)": (210.0, 297.0),
    "A3 (297 x 420 mm)": (297.0, 420.0), "A2 (420 x 594 mm)": (420.0, 594.0),
    "A1 (594 x 841 mm)": (594.0, 841.0), "A0 (841 x 1189 mm)": (841.0, 1189.0),
    "Letter (8.5 x 11 in)": (215.9, 279.4), "Legal (8.5 x 14 in)": (215.9, 355.6),
    "Tabloid (11 x 17 in)": (279.4, 431.8), "Custom": (0.0, 0.0),
}

LAYERS = [
    ("milkyway", QT_TRANSLATE_NOOP("SkychartEngine", "Milky Way"),
     QT_TRANSLATE_NOOP("SkychartEngine", "The Milky Way filled with its isophotes"), True),
    ("halpha", QT_TRANSLATE_NOOP("SkychartEngine", "Emission Nebulae"),
     QT_TRANSLATE_NOOP("SkychartEngine", "Real shapes of emission nebulae from the all-sky H-alpha map "
                                         "(Finkbeiner 2003, 6' resolution)"), True),
    ("dust", QT_TRANSLATE_NOOP("SkychartEngine", "Dark Nebulae"),
     QT_TRANSLATE_NOOP("SkychartEngine", "Real shapes of dark nebulae from 2MASS extinction (Dobashi 2011, 2' "
                                         "resolution); SFD 1998 dust map beyond |b| 70°"), True),
    ("reflection", QT_TRANSLATE_NOOP("SkychartEngine", "Reflection Nebulae"),
     QT_TRANSLATE_NOOP("SkychartEngine", "Reflection nebulae: their real outlines (Nebula Outlines layer) "
                                         "or their catalog sizes"), True),
    ("grid", QT_TRANSLATE_NOOP("SkychartEngine", "Grid"),
     QT_TRANSLATE_NOOP("SkychartEngine", "Grid in ICRS equatorial coordinates"), True),
    ("ecliptic", QT_TRANSLATE_NOOP("SkychartEngine", "Ecliptic"),
     QT_TRANSLATE_NOOP("SkychartEngine", "The ecliptic great circle"), False),
    ("galactic", QT_TRANSLATE_NOOP("SkychartEngine", "Galactic Equator"),
     QT_TRANSLATE_NOOP("SkychartEngine", "The ICRS galactic equator great circle"), False),
    ("borders", QT_TRANSLATE_NOOP("SkychartEngine", "Constellation Borders"),
     QT_TRANSLATE_NOOP("SkychartEngine", "Borders of the constellations"), True),
    ("lines", QT_TRANSLATE_NOOP("SkychartEngine", "Constellation Lines"),
     QT_TRANSLATE_NOOP("SkychartEngine", "Asterisms of the constellations"), True),
    ("connames", QT_TRANSLATE_NOOP("SkychartEngine", "Constellation Names"),
     QT_TRANSLATE_NOOP("SkychartEngine", "Names of the constellations"), True),
    ("messier", "Messier",
     QT_TRANSLATE_NOOP("SkychartEngine", "Messier catalog (110 objects)"), True),
    ("ngc", "NGC",
     QT_TRANSLATE_NOOP("SkychartEngine", "New General Catalogue (OpenNGC)"), True),
    ("ic", "IC",
     QT_TRANSLATE_NOOP("SkychartEngine", "Index Catalogue (OpenNGC)"), True),
    ("other", QT_TRANSLATE_NOOP("SkychartEngine", "Other DSO"),
     QT_TRANSLATE_NOOP("SkychartEngine", "OpenNGC addendum (Barnard, Melotte, Collinder...)"), False),
    ("sharpless", "Sharpless",
     QT_TRANSLATE_NOOP("SkychartEngine", "Sh2 HII regions (SASpro catalog)"), False),
    ("lbn", "LBN",
     QT_TRANSLATE_NOOP("SkychartEngine", "Lynds bright nebulae (SASpro catalog)"), False),
    ("ldn", "LDN",
     QT_TRANSLATE_NOOP("SkychartEngine", "Lynds dark nebulae (SASpro catalog)"), False),
    ("abell", "Abell",
     QT_TRANSLATE_NOOP("SkychartEngine", "Abell galaxy clusters (SASpro catalog)"), False),
    ("png", "PNG",
     QT_TRANSLATE_NOOP("SkychartEngine", "Galactic planetary nebulae (SASpro catalog)"), False),
    ("caldwell", "Caldwell",
     QT_TRANSLATE_NOOP("SkychartEngine", "Caldwell catalog (109 objects): Caldwell numbers on their labels"), False),
    ("vdb", "vdB",
     QT_TRANSLATE_NOOP("SkychartEngine", "Van den Bergh reflection nebulae (1966)"), False),
    ("ced", "Cederblad",
     QT_TRANSLATE_NOOP("SkychartEngine", "Cederblad bright diffuse nebulae (1946)"), False),
    ("outlines", QT_TRANSLATE_NOOP("SkychartEngine", "Nebula Outlines"),
     QT_TRANSLATE_NOOP("SkychartEngine", "Real outlines of nebulae at three brightness levels (OpenNGC)"), True),
    ("stars", QT_TRANSLATE_NOOP("SkychartEngine", "Bright Stars"),
     QT_TRANSLATE_NOOP("SkychartEngine", "HYG 4.1: bright stars with names, Bayer letters and B-V colors"), True),
    ("gaia", QT_TRANSLATE_NOOP("SkychartEngine", "Gaia (local)"),
     QT_TRANSLATE_NOOP("SkychartEngine", "All other stars, from SASpro's local Gaia library "
                                         "(colors from the XP spectra when installed)"), True),
    ("starnames", QT_TRANSLATE_NOOP("SkychartEngine", "Star Names"),
     QT_TRANSLATE_NOOP("SkychartEngine", "Proper names of bright stars"), True),
    ("bayer", "Bayer / Flamsteed",
     QT_TRANSLATE_NOOP("SkychartEngine", "Bayer letters and Flamsteed numbers"), True),
    ("variable", QT_TRANSLATE_NOOP("SkychartEngine", "Variable Stars"),
     QT_TRANSLATE_NOOP("SkychartEngine", "Mark catalogued variable stars (GCVS designation)"), True),
    ("double", QT_TRANSLATE_NOOP("SkychartEngine", "Double Stars"),
     QT_TRANSLATE_NOOP("SkychartEngine", "Mark double stars (Washington Double Star catalog)"), True),
]


@dataclass
class ChartParams:
    ra: float = 283.0            # degrees
    dec: float = 36.9
    fov: float = 40.0            # horizontal field, degrees
    projection: str = "Stereographic"
    rotation: float = 0.0
    mirrored: bool = False
    page_format: str = "A4 (210 x 297 mm)"
    landscape: bool = True
    page_w: float = 297.0
    page_h: float = 210.0
    margin: float = 10.0
    title: str = ""
    layers: dict = field(default_factory=lambda: {k: on for k, _n, _d, on in LAYERS})
    # contents
    star_mag_auto: bool = True
    star_mag: float = 8.8
    star_min: float = 0.30       # smallest star diameter, mm
    star_max: float = 3.60       # largest star diameter, mm
    halos: bool = True
    colored_stars: bool = True
    online_colors: bool = True   # Gaia BP-RP from the archive for stars beyond the local XP library
    dso_mag_auto: bool = True
    dso_mag: float = 12.3
    dso_min: float = 1.6         # smallest DSO symbol, mm
    # rendering
    text_scale: float = 1.0
    graphics_scale: float = 1.0
    black_white: bool = False
    legend: bool = True
    font: str = ""
    text_as_paths: bool = True
    # image outline (list of [ra, dec])
    outline: list = field(default_factory=list)
    outline_name: str = ""
    image_mag: float = 0.0       # limiting magnitude measured on the outlined image (0 = none)
    image_stars: int = 0
    ref_grid: dict = field(default_factory=dict)   # linear WCS of the reference image
    # ---- contents (stars) ----
    star_density: float = 20.0   # automatic limit: at most this many stars per cm2 of map
    star_names: list = field(default_factory=list)   # chosen proper names ([] = automatic)
    halo_width: float = 0.20     # mm
    halo_map_bg: bool = True     # halos take the map background colour
    halo_color: str = "#ffffff"
    halo_alpha: int = 255
    outlined_stars: bool = False
    star_outline_color: str = "#000000"
    star_outline_width: float = 0.10
    # ---- rendering ----
    bg_color: str = "#ffffff"
    map_color: str = "#ffffff"
    frame_color: str = "#000000"
    frame_alpha: int = 255
    remove_duplicates: bool = True
    label_opt: bool = True
    overlap_stars: bool = False
    outlined_labels: bool = True
    leader_lines: bool = True
    leader_color: str = "#303030"
    leader_width: float = 0.08
    reduction: float = 0.5
    dso_styles: dict = field(default_factory=dict)
    legend_pos: str = "Bottom"
    title_font: str = ""
    title_size: float = 12.0     # points
    title_bold: bool = True
    title_italic: bool = False
    text_font: str = ""
    text_size: float = 6.0       # points
    text_bold: bool = False
    text_italic: bool = False
    layer_marks: dict = field(default_factory=dict)
    layer_labels: dict = field(default_factory=dict)
    # ---- output ----
    out_svg: bool = False
    out_pdf: bool = False
    out_png: bool = False
    out_image: bool = True
    svg_path: str = ""
    pdf_path: str = ""
    png_path: str = ""
    resolution: float = 300.0
    res_unit: str = "pixels per inch"
    image_id: str = ""
    match_image: bool = False    # image output on the reference image's own pixel grid
    # atlas: multi-page PDF of a region (see render_atlas_pdf)
    atlas_region: str = "constellation"
    atlas_fov: float = 15.0      # horizontal field of every page, degrees
    atlas_overlap: float = 10.0  # percent
    # labels moved, rewritten, hidden or given a leader line by hand, by label key
    # (see ChartRenderer.label_boxes): {"dx", "dy": baseline-left offset from the
    # object (mm); "text"; "hide"; "leader": True / False}
    label_edits: dict = field(default_factory=dict)
    # Drawn over a survey photograph (Finder Chart): dark-sky palette, transparent
    # page, no fills, frame, edge labels or legend. Set by render_overlay().
    overlay: bool = False
    # Unnamed main stars fall back to their HD/HIP number on narrow charts. Right
    # for a printed chart; noise on an image view, which turns it off.
    catalog_ids: bool = True

    def dpi(self):
        return self.resolution * (2.54 if self.res_unit.startswith("pixels per cm") else 1.0)

    def marks(self, key):
        return bool(self.layers.get(key)) and self.layer_marks.get(key, True)

    def labels(self, key):
        return bool(self.layers.get(key)) and self.layer_labels.get(key, True)

    def page_size(self):
        if self.page_format in PAGE_FORMATS and self.page_format != "Custom":
            w, h = PAGE_FORMATS[self.page_format]
            return (max(w, h), min(w, h)) if self.landscape else (min(w, h), max(w, h))
        return self.page_w, self.page_h


LINE_TYPES = ["Solid", "Dash", "Dot", "Dash-dot"]
DSO_STYLE_DEFAULTS = {
    "Galaxy": ("Solid", "#c8323c", 255, "#c8323c", 56),
    "Group of galaxies": ("Dash", "#c8323c", 255, "#c8323c", 0),
    "Open cluster": ("Dash", "#c08a00", 255, "#c08a00", 56),
    "Globular cluster": ("Solid", "#c08a00", 255, "#c08a00", 56),
    "Planetary nebula": ("Solid", "#22885a", 255, "#22885a", 56),
    "Bright nebula": ("Solid", "#22885a", 255, "#22885a", 56),
    "Reflection nebula": ("Dash-dot", "#3a72c0", 255, "#3a72c0", 56),
    "Cluster with nebula": ("Solid", "#22885a", 255, "#22885a", 56),
    "Dark nebula": ("Dot", "#7a5a3a", 255, "#7a5a3a", 32),
    "Stellar association": ("Dot", "#c08a00", 255, "#c08a00", 0),
}


def dso_style(P, kind):
    """(line type, line QColor, fill QColor or None) for a deep-sky object kind."""
    name = KIND_NAMES[kind]
    st = (P.dso_styles or {}).get(name) or DSO_STYLE_DEFAULTS[name]
    lt, lc, la, fc, fa = st
    if P.black_white:
        lc, fc = "#000000", "#000000"
        fa = min(int(fa), 40)
    line = QColor(lc)
    line.setAlpha(int(la))
    fill = None
    if int(fa) > 0:
        fill = QColor(fc)
        fill.setAlpha(int(fa))
    return lt, line, fill


def pen_dash(pen, line_type, w):
    if line_type == "Dash":
        pen.setDashPattern([3.0, 2.0])
    elif line_type == "Dot":
        pen.setDashPattern([0.6, 1.6])
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    elif line_type == "Dash-dot":
        pen.setDashPattern([3.0, 1.5, 0.6, 1.5])


# nebula boundaries on the all-sky maps (H-alpha excess in rayleigh, dust contrast in dex)
NEB_HA_LEVEL = 80.0
NEB_DUST_LEVEL = 0.32


def fov_star_mag(fov_deg: float) -> float:
    """Automatic star limit from the field of view (PixInsight-like: 40 deg -> 8.8,
    70 deg -> 7.7, 10 deg -> 11.5, 2 deg -> 14.7)."""
    return float(np.clip(16.06 - 4.53 * math.log10(max(fov_deg, 0.05)), 4.0, 17.0))


def auto_star_mag(mm_per_deg: float) -> float:
    return float(np.clip(8.8 + 5.0 * math.log10(max(mm_per_deg, 1e-6) / 6.7), 4.5, 16.0))


def fmt_ra(ra_deg, prec=0):
    h = (ra_deg % 360.0) / 15.0
    tot = round(h * 3600.0 * 10 ** prec) / 10 ** prec
    hh = int(tot // 3600) % 24
    mm = int((tot % 3600) // 60)
    ss = tot % 60
    return f"{hh:02d}h{mm:02d}m{ss:0{2 + (prec + 1 if prec else 0)}.{prec}f}s"


def fmt_dec(dec_deg, prec=0):
    sg = "-" if dec_deg < 0 else "+"
    tot = round(abs(dec_deg) * 3600.0 * 10 ** prec) / 10 ** prec
    dd = int(tot // 3600)
    mm = int((tot % 3600) // 60)
    ss = tot % 60
    return f"{sg}{dd:02d}°{mm:02d}′{ss:0{2 + (prec + 1 if prec else 0)}.{prec}f}″"


def parse_ra(text: str) -> float:
    """Hours (sexagesimal or decimal) -> degrees. A trailing 'd' or '°' means degrees."""
    t = text.strip().lower()
    if not t:
        raise ValueError("empty RA")
    is_deg = t.endswith("d") or t.endswith("°") or "deg" in t
    parts = [float(x) for x in re.findall(r"[-+]?\d+(?:\.\d+)?", t)]
    if not parts:
        raise ValueError("bad RA")
    if is_deg:
        return parts[0] % 360.0
    while len(parts) < 3:
        parts.append(0.0)
    return ((parts[0] + parts[1] / 60.0 + parts[2] / 3600.0) * 15.0) % 360.0


def parse_dec(text: str) -> float:
    t = text.strip()
    parts = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", t)]
    if not parts:
        raise ValueError("bad Dec")
    while len(parts) < 3:
        parts.append(0.0)
    v = parts[0] + parts[1] / 60.0 + parts[2] / 3600.0
    if t.startswith("-") or t.startswith("−"):
        v = -v
    return max(-90.0, min(90.0, v))


# -----------------------------------------------------------------------------
# Renderer
# -----------------------------------------------------------------------------
COLORS = {
    "page": "#ffffff", "map": "#ffffff", "frame": "#000000", "text": "#111111",
    "mw": ["#e7eef8", "#d4dff1", "#c2d2ec", "#b3c7e8", "#a6bee4", "#9ab4e0", "#8eaadb"],
    "grid": "#c9c9c9", "ecliptic": "#d19a2a", "galactic": "#7f8fd6",
    "border": "#cfa9a9", "line": "#5f84c9", "conname": "#93a9d3",
    "label": "#1a1a1a", "halo": "#ffffff", "outline": "#e0452a",
    "star_none": "#30303a",
    "halpha": ("#2c9a68", "#3aa877"),
    "dust": ("#5e5648", "#6d6455"),
    "reflection": ("#4a6cc9", "#7f9ae0"),
    "outline_fill": {
        K_NEB: ("#2c9a68", ["#dcf1e6", "#c3e8d5", "#a8dcc1"]),
        K_RFN: ("#5878d2", ["#dde5f9", "#cad6f5", "#b6c7f0"]),
        K_DARK: ("#7a7a7a", ["#ededed", "#e2e2e2", "#d6d6d6"]),
    },
    "dso": {
        K_GALAXY: ("#cf4f5b", "#f7cdd0"), K_GROUP: ("#cf4f5b", None),
        K_OC: ("#a47d1e", "#f4e3a6"), K_GC: ("#a47d1e", "#f4e3a6"),
        K_PN: ("#2c9a68", "#c4ead7"), K_NEB: ("#2c9a68", "#aadfc3"),
        K_CLNEB: ("#2c9a68", "#aadfc3"), K_RFN: ("#5878d2", "#cdd9f6"),
        K_DARK: ("#7a7a7a", None), K_ASSOC: ("#8a7a5a", None),
    },
}
COLORS_BW = {
    "page": "#ffffff", "map": "#ffffff", "frame": "#000000", "text": "#000000",
    "mw": ["#f4f4f4", "#ececec", "#e3e3e3", "#dadada", "#d0d0d0", "#c6c6c6", "#bcbcbc"],
    "grid": "#bdbdbd", "ecliptic": "#555555", "galactic": "#555555",
    "border": "#9a9a9a", "line": "#444444", "conname": "#9a9a9a",
    "label": "#000000", "halo": "#ffffff", "outline": "#000000",
    "star_none": "#000000",
    "halpha": ("#555555", "#777777"),
    "dust": ("#333333", "#444444"),
    "reflection": ("#555555", "#888888"),
    "outline_fill": {k: ("#000000", ["#f0f0f0", "#e2e2e2", "#d2d2d2"]) for k in (K_NEB, K_RFN, K_DARK)},
    "dso": {k: ("#000000", ("#e6e6e6" if k in (K_GALAXY, K_OC, K_GC, K_PN, K_NEB, K_CLNEB, K_RFN) else None))
            for k in range(10)},
}


# Over a survey photograph: light linework and text on dark halos, so the chart
# reads against black sky without hiding the image under it.
COLORS_OVERLAY = dict(COLORS)
COLORS_OVERLAY.update({
    "page": "#000000", "map": "#000000", "frame": "#f0f0f0", "text": "#f0f0f0",
    "grid": "#8a8a8a", "ecliptic": "#e6b55a", "galactic": "#a6b4ff",
    "border": "#d99a9a", "line": "#86adff", "conname": "#b4c6ea",
    "label": "#f4f4f4", "halo": "#000000", "outline": "#ff7a5c",
    "star_none": "#d0d0d0",
})
# Deep-sky symbols over a photograph: brighter lines, no fills.
OVERLAY_DSO_STYLES = {
    "Galaxy": ("Solid", "#ff7d86", 255, "#ff7d86", 0),
    "Group of galaxies": ("Dash", "#ff7d86", 255, "#ff7d86", 0),
    "Open cluster": ("Dash", "#ffd25a", 255, "#ffd25a", 0),
    "Globular cluster": ("Solid", "#ffd25a", 255, "#ffd25a", 0),
    "Planetary nebula": ("Solid", "#6be0a6", 255, "#6be0a6", 0),
    "Bright nebula": ("Solid", "#6be0a6", 255, "#6be0a6", 0),
    "Reflection nebula": ("Dash-dot", "#86adff", 255, "#86adff", 0),
    "Cluster with nebula": ("Solid", "#6be0a6", 255, "#6be0a6", 0),
    "Dark nebula": ("Dot", "#c8a882", 255, "#c8a882", 0),
    "Stellar association": ("Dot", "#ffd25a", 255, "#ffd25a", 0),
}


# Star colour by B-V, a continuous ramp of mid tones: blue, a blue grey, a warm grey for
# the white (F/G) stars, then gold, orange and red. Every colour shows on white paper
# and on the light Milky Way; white itself would not, and black would read as a hole.
_STAR_RAMP = ((-0.30, (0x1b, 0x35, 0xd0)), (0.00, (0x23, 0x47, 0xc8)), (0.25, (0x45, 0x61, 0xa8)),
              (0.40, (0x5d, 0x66, 0x78)), (0.52, (0x66, 0x65, 0x5a)), (0.68, (0x8a, 0x72, 0x3a)),
              (0.90, (0xb1, 0x7a, 0x2a)), (1.15, (0xc4, 0x66, 0x1a)), (1.45, (0xc9, 0x47, 0x1c)))
STAR_NO_CI = "#7a7a84"            # no colour data
_STAR_COLORS = {}


def star_color(ci: float) -> str:
    if ci != ci:
        return STAR_NO_CI
    q = round(min(max(ci, -0.30), 1.45) * 50.0) / 50.0     # steps of 0.02 mag
    c = _STAR_COLORS.get(q)
    if c is None:
        for (c0, a), (c1, b) in zip(_STAR_RAMP, _STAR_RAMP[1:]):
            if q <= c1:
                t = (q - c0) / (c1 - c0)
                break
        c = _STAR_COLORS[q] = "#%02x%02x%02x" % tuple(round(u + t * (v - u)) for u, v in zip(a, b))
    return c


_ON_DARK = {}


def star_color_on_dark(col: str) -> str:
    """The same hue, light enough to show on a dark background."""
    c = _ON_DARK.get(col)
    if c is None:
        q = QColor(col)
        h, sat, l, _a = q.getHslF()
        if l < 0.70:
            q = QColor.fromHslF(max(h, 0.0), min(sat, 0.75), 0.70 + 0.25 * (1.0 - sat))
        c = _ON_DARK[col] = q.name()
    return c


# FITS codes of the zenithal projections (all of them exactly the ones drawn here)
_FITS_PROJ = {"Stereographic": "STG", "Gnomonic": "TAN", "Orthographic": "SIN",
              "Azimuthal equidistant": "ARC", "Lambert equal-area": "ZEA"}
_PROJ_OF_FITS = {v: k for k, v in _FITS_PROJ.items()}


def ref_grid_from_wcs(wcs, w, h) -> dict:
    """Linear part of an image's celestial WCS (SIP distortions are ignored)."""
    ww = wcs.wcs
    code = ""
    try:
        toks = [t for t in str(ww.ctype[0]).split("-") if t]
        code = toks[1].upper() if len(toks) > 1 else ""
    except Exception:
        pass
    if not str(ww.ctype[0]).upper().startswith("RA"):
        return {}
    cd = np.asarray(wcs.pixel_scale_matrix, dtype=np.float64)
    return {"w": int(w), "h": int(h), "crval": [float(ww.crval[0]), float(ww.crval[1])],
            "crpix0": [float(ww.crpix[0]) - 1.0, float(ww.crpix[1]) - 1.0],
            "cd": cd.tolist(), "proj": _PROJ_OF_FITS.get(code, "Gnomonic")}


def ref_grid_geometry(g: dict, k: float):
    """Chart geometry reproducing a reference image's pixel grid at k px/mm:
    (ra0, dec0, projection, rotation_deg, mirrored, scale_mm_per_rad, cx_mm, cy_mm, w_mm, h_mm).
    Pixel offset = k * scale * (pi/180) * M(rot, mirror) @ (x, y) intermediate world
    coordinates in degrees (x east, y north), with M = [[c*m, -s], [-s*m, -c]] and
    m = -1 for the normal (east-left) orientation, +1 mirrored."""
    B = np.linalg.inv(np.asarray(g["cd"], dtype=np.float64))
    det = float(np.linalg.det(B))
    m = -1.0 if det > 0 else 1.0
    c = math.sqrt(abs(det))                       # pixels per degree
    M = B / c
    cr, sr = float(M[0, 0]) * m, -float(M[0, 1])
    rot = math.degrees(math.atan2(sr, cr))
    scale = c / (k * D2R)
    cx, cy = (g["crpix0"][0] + 0.5) / k, (g["crpix0"][1] + 0.5) / k
    return (g["crval"][0], g["crval"][1], g.get("proj", "Gnomonic"), rot, m > 0, scale,
            cx, cy, g["w"] / k, g["h"] / k)


def chart_wcs_header(r, k: float, w: int, h: int):
    """FITS header with the exact WCS of a chart rendered at k px/mm (pixel (0,0) is the
    top-left pixel, as SASpro uses image rows)."""
    from astropy.io import fits
    pr = r.proj
    m = 1.0 if pr.mir else -1.0
    cr, sr = math.cos(pr.rot), math.sin(pr.rot)
    c = k * pr.scale * D2R
    A = c * np.array([[cr * m, -sr], [-sr * m, -cr]])
    CD = np.linalg.inv(A)
    code = _FITS_PROJ.get(pr.kind, "STG")
    hdr = fits.Header()
    hdr["NAXIS"] = 2
    hdr["NAXIS1"] = int(w)
    hdr["NAXIS2"] = int(h)
    hdr["WCSAXES"] = 2
    hdr["CTYPE1"] = "RA---" + code
    hdr["CTYPE2"] = "DEC--" + code
    hdr["CUNIT1"] = "deg"
    hdr["CUNIT2"] = "deg"
    hdr["CRVAL1"] = math.degrees(pr.ra0) % 360.0
    hdr["CRVAL2"] = math.degrees(pr.dec0)
    hdr["CRPIX1"] = k * pr.cx + 0.5
    hdr["CRPIX2"] = k * pr.cy + 0.5
    hdr["CD1_1"], hdr["CD1_2"] = float(CD[0, 0]), float(CD[0, 1])
    hdr["CD2_1"], hdr["CD2_2"] = float(CD[1, 0]), float(CD[1, 1])
    hdr["LONPOLE"] = 180.0
    hdr["RADESYS"] = "ICRS"
    hdr["EQUINOX"] = 2000.0
    hdr["CREATOR"] = "Seti Astro Suite Pro sky chart"
    return hdr


class ChartRenderer:
    """Computes and paints one chart. Painter units are millimetres."""

    def __init__(self, params: ChartParams, data: ChartData, log=print, wait_online=False,
                 projection=None):
        self.wait_online = wait_online       # outputs wait for the online colours
        self._match = None
        # A ready-made projection (WcsProjection) supplies the whole geometry:
        # the page is its image, edge to edge, with no frame, margin or legend.
        self._custom = projection
        if params.match_image and params.ref_grid:
            # the chart takes the reference image's own geometry and pixel grid
            ra0, dec0, kind, rot, mir, sc, cx, cy, pw, ph = ref_grid_geometry(
                params.ref_grid, params.dpi() / 25.4)
            pr = Projection(ra0, dec0, kind, rot, mir)
            half = float(pr.Rinv(np.array([pw / 2.0 / sc]))[0])
            fov = 2.0 * half * R2D if half == half else params.fov
            params = replace(params, ra=ra0, dec=dec0, projection=kind, rotation=rot,
                             mirrored=mir, fov=fov, legend=False)
            self._match = (sc, cx, cy, pw, ph)
        self.p = params
        self.d = data
        self.log = log
        if params.overlay:
            C = dict(COLORS_OVERLAY)
        else:
            C = dict(COLORS_BW if params.black_white else COLORS)
            if not params.black_white:
                C["page"], C["map"] = params.bg_color, params.map_color
            fc = QColor(params.frame_color)
            fc.setAlpha(int(params.frame_alpha))
            C["frame"] = C["text"] = fc
            C["halo"] = params.map_color if params.halo_map_bg else params.halo_color
        # nebula shapes follow the deep-sky object styles
        for key, kind in (("halpha", K_NEB), ("dust", K_DARK), ("reflection", K_RFN)):
            _lt, lc, fl = dso_style(params, kind)
            C[key] = (lc.name(), (fl or lc).name())
        self.C = C
        self.info = {}
        self._layout()

    # ---- layout ----------------------------------------------------------
    def _layout(self):
        P = self.p
        if self._custom is not None:
            pr = self._custom
            self.pw, self.ph = pr.page_w, pr.page_h
            self.legend_h = 0.0
            self.frame = (0.0, 0.0, self.pw, self.ph)
            self.proj = pr
            self.fov_w, self.fov_h = pr.fov_w, pr.fov_h
            self.mm_per_deg = pr.mm_per_deg
            self.star_mag = P.star_mag if not P.star_mag_auto else fov_star_mag(self.fov_w)
            self.dso_mag = min(self.star_mag + 3.5, 20.0) if P.dso_mag_auto else P.dso_mag
            self._visible_range()
            return
        self.pw, self.ph = P.page_size()
        ts = P.text_scale
        pad = 5.0 * ts if P.layers.get("grid", True) else 0.0
        m = P.margin
        self.legend_h = (25.0 * ts * max(1.0, P.text_size / 6.0, P.title_size / 12.0)) if P.legend else 0.0
        top = P.legend and P.legend_pos == "Top"
        x0, y0 = m + pad, m + pad + (self.legend_h if top else 0.0)
        x1 = self.pw - m - pad
        y1 = self.ph - m - pad - (0.0 if top else self.legend_h)
        if x1 - x0 < 20 or y1 - y0 < 20:
            raise ValueError("The page is too small for the chosen margin and legend.")
        if self._match is not None:
            # the whole page is the map, pixel for pixel the reference image
            self.pw, self.ph = self._match[3], self._match[4]
            self.legend_h = 0.0
            x0, y0, x1, y1 = 0.0, 0.0, self.pw, self.ph
        self.frame = (x0, y0, x1, y1)
        fov = min(P.fov, _PROJ_FOVMAX.get(P.projection, 240.0))
        self.proj = Projection(P.ra, P.dec, P.projection, P.rotation, P.mirrored)
        self.proj.fit(fov, x1 - x0, (x0 + x1) / 2.0, (y0 + y1) / 2.0)
        if self._match is not None:
            self.proj.scale, self.proj.cx, self.proj.cy = self._match[0], self._match[1], self._match[2]
        self.fov_w = fov
        _, dtop = self.proj.inverse(np.array([(x0 + x1) / 2.0] * 2), np.array([y0, y1]))
        # vertical field measured through the centre
        r = (y1 - y0) / 2.0 / self.proj.scale
        t = self.proj.Rinv(np.array([r]))[0]
        self.fov_h = float(2.0 * t * R2D) if t == t else 180.0
        self.mm_per_deg = self.proj.mm_per_deg
        if not P.star_mag_auto:
            self.star_mag = P.star_mag
        else:
            # balanced for the field of view; a reference image shallower than that
            # lowers the limit to what the image actually shows
            self.star_mag = fov_star_mag(self.fov_w)
            if P.image_mag and P.outline:
                self.star_mag = min(self.star_mag, P.image_mag)
        self.dso_mag = min(self.star_mag + 3.5, 20.0) if P.dso_mag_auto else P.dso_mag
        self._visible_range()

    def _visible_range(self):
        x0, y0, x1, y1 = self.frame
        gx, gy = np.meshgrid(np.linspace(x0, x1, 25), np.linspace(y0, y1, 25))
        ra, dec = self.proj.inverse(gx.ravel(), gy.ravel())
        self.all_sky = False
        if np.isnan(dec).any():
            self.all_sky = True
            self.dec_lo, self.dec_hi, self.ra_lo, self.ra_hi = -90.0, 90.0, 0.0, 360.0
            self.pole_in = True
            return
        self.dec_lo, self.dec_hi = float(dec.min()), float(dec.max())
        self.pole_in = False
        for pd in (90.0, -90.0):
            px, py, th = self.proj.project(0.0, pd)
            if x0 <= px <= x1 and y0 <= py <= y1 and th < self.proj.tmax:
                self.pole_in = True
                if pd > 0:
                    self.dec_hi = 90.0
                else:
                    self.dec_lo = -90.0
        if self.pole_in:
            self.ra_lo, self.ra_hi = 0.0, 360.0
        else:
            dra = (ra - self.p.ra + 180.0) % 360.0 - 180.0
            self.ra_lo, self.ra_hi = self.p.ra + float(dra.min()), self.p.ra + float(dra.max())
            if self.ra_hi - self.ra_lo > 300:
                self.ra_lo, self.ra_hi = 0.0, 360.0

    def _atlas_tags(self, ts):
        """Boxes inside the frame of an atlas page that give the page beyond each side:
        (x, y, w, h, text, size)."""
        refs = getattr(self, "atlas_refs", None) or {}
        if not refs:
            return []
        x0, y0, x1, y1 = self.frame
        s = 2.4 * ts
        arrow = {"top": "↑", "bottom": "↓", "left": "←", "right": "→"}
        g = 0.9 * ts
        out = []
        for side, n in refs.items():
            text = f"{arrow[side]} {n}"
            w = self.T.width(text, s, True) + 1.6 * ts
            h = s + 1.0 * ts
            if side == "top":
                bx, by = (x0 + x1 - w) / 2.0, y0 + g
            elif side == "bottom":
                bx, by = (x0 + x1 - w) / 2.0, y1 - g - h
            elif side == "left":
                bx, by = x0 + g, (y0 + y1 - h) / 2.0
            else:
                bx, by = x1 - g - w, (y0 + y1 - h) / 2.0
            out.append((bx, by, w, h, text, s))
        return out

    def inside(self, x, y, pad=0.0):
        x0, y0, x1, y1 = self.frame
        return (x >= x0 + pad) & (x <= x1 - pad) & (y >= y0 + pad) & (y <= y1 - pad)

    # ---- main entry --------------------------------------------------------
    def render(self, painter: QPainter):
        P, C = self.p, self.C
        # layers that only draw marks are off when their markers are off
        L = dict(P.layers)
        for k in ("milkyway", "halpha", "dust", "reflection", "ecliptic", "galactic", "borders", "lines",
                  "outlines", "variable", "double"):
            L[k] = P.marks(k)
        self.L = L
        gs, ts = P.graphics_scale, P.text_scale
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        fam = P.font or QApplication.font().family()
        self.T = TextEngine(fam, P.text_as_paths)
        x0, y0, x1, y1 = self.frame
        self.placer = Placer(self.frame)
        # every label drawn (for moving them by hand) and those hidden by hand
        self.label_boxes, self.label_hidden = [], []
        self.edge_labels = []
        self.kinds_drawn = set()
        self.has_var = self.has_dbl = False

        if not P.overlay:          # an overlay leaves the photograph showing through
            painter.fillRect(QRectF(0, 0, self.pw, self.ph), QColor(C["page"]))
            painter.fillRect(QRectF(x0, y0, x1 - x0, y1 - y0), QColor(C["map"]))
        painter.setBrush(Qt.BrushStyle.NoBrush)

        if P.marks("milkyway"):
            self._draw_milkyway(painter)
        self.ha_lookup = self.dust_lookup = None
        self.outlined = set()
        self._neb_regions = []
        self.info["outlines"] = 0
        if L.get("dust") or L.get("halpha") or L.get("outlines"):
            self._draw_nebulae(painter, gs)
        # what lies under the stars, for halos in the background colour and for white
        # stars on dark backgrounds (only needed when the map is not one plain colour)
        self._bg_image = None
        if not P.overlay and ((P.halo_map_bg and (P.halos or P.outlined_labels))
                              or not P.black_white) and (
                P.marks("milkyway") or L.get("dust") or L.get("halpha") or L.get("outlines")):
            try:
                self._bg_image = self._background_image(gs)
            except Exception as e:
                self.log(f"Star halos keep the map colour: {e}")
        if L.get("grid"):
            self._draw_grid(painter, gs)
        if not P.labels("grid"):
            self.edge_labels = []
        if L.get("ecliptic"):
            lam = np.linspace(0, 360, 721) * D2R
            eps = 23.4392911 * D2R
            ra = np.arctan2(np.sin(lam) * math.cos(eps), np.cos(lam)) * R2D
            dec = np.arcsin(math.sin(eps) * np.sin(lam)) * R2D
            self._stroke_sky(painter, ra, dec, C["ecliptic"], 0.22 * gs, dash=(4, 2.5))
        if L.get("galactic"):
            l = np.linspace(0, 360, 721) * D2R
            A = np.array([[-0.0548755604, +0.4941094279, -0.8676661490],
                          [-0.8734370902, -0.4448296300, -0.1980763734],
                          [-0.4838350155, +0.7469822445, +0.4559837762]])
            v = A @ np.vstack([np.cos(l), np.sin(l), np.zeros_like(l)])
            self._stroke_sky(painter, np.arctan2(v[1], v[0]) * R2D, np.arcsin(v[2]) * R2D,
                             C["galactic"], 0.22 * gs, dash=(4, 2.5))
        if P.marks("borders"):
            for seg in self.d.con_bounds:
                ra, dec = self._densify(seg)
                self._stroke_sky(painter, ra, dec, C["border"], 0.16 * gs)
        if P.labels("connames"):
            self._draw_connames(painter, ts)

        stars = self._select_stars()
        if P.marks("lines"):
            self._draw_conlines(painter, stars, gs)
        dsos = self._select_dsos()
        self._last_dsos = dsos
        self._draw_dsos(painter, dsos, gs)
        if P.outline:
            o = np.array(P.outline, dtype=np.float64)
            self._stroke_sky(painter, o[:, 0], o[:, 1], C["outline"], 0.30 * gs)
        if P.marks("stars") or P.marks("gaia"):
            self._draw_stars(painter, self._marked_stars(stars), gs)
        tags = self._atlas_tags(ts)
        for bx, by, bw, bh, _t, _s in tags:            # labels keep off the page references
            self.placer.add((bx, by, bx + bw, by + bh), ("atlas", 0), hard=True)
        self._draw_labels(painter, stars, dsos, ts)

        # frame + coordinate labels (an overlay has the host chart's own axes)
        if not P.overlay:
            pen = QPen(QColor(C["frame"]), 0.25 * gs)
            pen.setJoinStyle(Qt.PenJoinStyle.MiterJoin)
            # (frame colour may be translucent)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(QRectF(x0, y0, x1 - x0, y1 - y0))
            for bx, by, bw, bh, text, s in tags:
                painter.setPen(QPen(QColor(C["frame"]), 0.18 * gs))
                painter.setBrush(QBrush(QColor(C["map"])))
                painter.drawRect(QRectF(bx, by, bw, bh))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                self.T.draw(painter, bx + bw / 2.0, by + bh / 2.0 + 0.36 * s, text, s, C["text"],
                            bold=True, align="c")
            self._draw_edge_labels(painter, ts, gs)
            if P.legend:
                self._draw_legend(painter, ts, gs)
        self.info["faintest"] = float(stars["mag"].max()) if len(stars["mag"]) else None
        self.info.update(stars=len(stars["x"]), dsos=len(dsos), star_mag=self.star_mag,
                         dso_mag=self.dso_mag, fov_w=self.fov_w, fov_h=self.fov_h,
                         mm_per_deg=self.mm_per_deg)

    # ---- generic sky polyline ---------------------------------------------
    @staticmethod
    def _densify(seg, step=1.0):
        ra, dec = seg[:, 0], seg[:, 1]
        out_ra, out_dec = [], []
        for k in range(len(ra) - 1):
            d = (ra[k + 1] - ra[k] + 180.0) % 360.0 - 180.0
            n = max(1, int(max(abs(d), abs(dec[k + 1] - dec[k])) / step))
            t = np.arange(n) / n
            out_ra.append(ra[k] + d * t)
            out_dec.append(dec[k] + (dec[k + 1] - dec[k]) * t)
        out_ra.append(ra[-1:])
        out_dec.append(dec[-1:])
        return np.concatenate(out_ra), np.concatenate(out_dec)

    def _stroke_sky(self, painter, ra, dec, color, width, dash=None, crossings=None, tag=None):
        x, y, th = self.proj.project(ra, dec)
        path = polyline_path(x, y, th < self.proj.tmax, self.frame, crossings, tag)
        if path.isEmpty():
            return
        pen = QPen(QColor(color), width)
        pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        if dash:
            pen.setDashPattern([dash[0], dash[1]])
        painter.strokePath(path, pen)

    # ---- Milky Way ---------------------------------------------------------
    def _gaia_library_dir(self):
        return gaia_library_dir()

    def _draw_milkyway(self, painter):
        F = self.d.milkyway_map(self._gaia_library_dir())
        if F is not None and self._draw_milkyway_gaia(painter, F):
            return
        self._draw_milkyway_polygons(painter)

    def _draw_milkyway_gaia(self, painter, F):
        """Isophotes of the Gaia integrated starlight, filled with nested shades."""
        P = self.p
        x0, y0, x1, y1 = self.frame
        key = ("mw", round(P.ra, 6), round(P.dec, 6), P.fov, P.projection, P.rotation, P.mirrored,
               tuple(round(v, 3) for v in self.frame))
        cache = self.d.__dict__.setdefault("_map_cache", {})
        if key in cache:
            xs, ys, Z, step = cache[key]
        else:
            nside = ChartData.MW_NSIDE
            pix_deg = math.degrees(math.sqrt(4 * math.pi / (12 * nside * nside)))
            sig_deg = max(0.9, 0.6 * pix_deg, self.fov_w / 60.0)      # smooth, map-like isophotes
            sig_mm = sig_deg * self.mm_per_deg
            W, H = x1 - x0, y1 - y0
            cell = max(sig_mm / 4.0, 0.2, math.sqrt((W + 6 * sig_mm) * (H + 6 * sig_mm) / 4.0e5))
            xs, ys = self._grid(min(3.0 * sig_mm, max(W, H)), cell)
            X, Y = np.meshgrid(xs, ys)
            ra, dec = self.proj.inverse(X.ravel(), Y.ravel())
            ok = ~(np.isnan(ra) | np.isnan(dec))
            vals = np.zeros(len(ra))
            if ok.any():
                vals[ok] = F[healpix_nest(nside, ra[ok] * D2R, dec[ok] * D2R)]
            vals = vals.reshape(X.shape)
            good = ok.reshape(X.shape) & (vals > 0)              # empty pixels: no data
            Z = self._blur(np.log10(np.where(good, vals, 1.0)), sig_mm / cell, good)
            step = max(0.15, 0.5 * cell)
            if len(cache) > 8:
                cache.clear()
            cache[key] = (xs, ys, Z, step)
        # levels: log10 flux, from the faint galactic outskirts to the bright star clouds.
        # The first five are calibrated pixel by pixel on PixInsight's own charts
        # (Lyra and Cepheus, 92-99 % agreement); the last two continue the series.
        levels = [-2.76, -2.59, -2.43, -2.32, -2.145, -1.98, -1.815]
        paths = self._contour_paths(xs, ys, Z, levels, step)
        if paths is None:
            return False
        painter.save()
        painter.setClipRect(QRectF(x0, y0, x1 - x0, y1 - y0))
        for k, path in enumerate(paths):
            painter.fillPath(path, QBrush(QColor(self.C["mw"][min(k, len(self.C["mw"]) - 1)])))
        painter.restore()
        return True

    def _draw_milkyway_polygons(self, painter):
        x0, y0, x1, y1 = self.frame
        s0 = math.sin(self.proj.dec0)
        # a galactic pole (never inside the Milky Way) as the parity reference
        refs = [(192.8595, 27.1283), (12.8595, -27.1283)]
        best = None
        for rr, rd in refs:
            px, py, th = self.proj.project(rr, rd)
            if best is None or th < best[2]:
                best = (float(px), float(py), float(th))
        for lvl, rings in enumerate(self.d.mw):
            proj_rings = []
            for ring in rings:
                x, y, _th = self.proj.project(ring[:, 0], ring[:, 1])
                proj_rings.append(np.column_stack([x, y]))
            # Winding numbers on the plane equal the true (spherical) coverage
            # minus the coverage of the projection's far point: compensate it.
            wref = winding_number(best[0], best[1], proj_rings)
            path = QPainterPath()
            path.setFillRule(Qt.FillRule.WindingFill)
            if wref:
                rect = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
                if winding_number((x0 + x1) / 2, (y0 + y1) / 2, [rect]) * wref > 0:
                    rect = rect[::-1]
                for _ in range(abs(wref)):
                    path.addPolygon(QPolygonF([QPointF(float(a), float(b)) for a, b in rect]))
                    path.closeSubpath()
            for pr in proj_rings:
                if pr[:, 0].max() < x0 or pr[:, 0].min() > x1 or pr[:, 1].max() < y0 or pr[:, 1].min() > y1:
                    continue
                c = clip_ring_rect(pr, x0, y0, x1, y1)
                if len(c) >= 3:
                    path.addPolygon(QPolygonF([QPointF(float(a), float(b)) for a, b in c]))
                    path.closeSubpath()
            if not path.isEmpty():
                painter.fillPath(path, QBrush(QColor(self.C["mw"][min(lvl, len(self.C["mw"]) - 1)])))

    # ---- emission and dark nebulae from all-sky maps -------------------------
    def _grid(self, margin_mm, cell):
        x0, y0, x1, y1 = self.frame
        xs = np.arange(x0 - margin_mm, x1 + margin_mm + cell, cell)
        ys = np.arange(y0 - margin_mm, y1 + margin_mm + cell, cell)
        return xs, ys

    def _sample(self, arr, xs, ys):
        """Map values on a grid of chart positions (NaN outside the sky domain)."""
        X, Y = np.meshgrid(xs, ys)
        ra, dec = self.proj.inverse(X.ravel(), Y.ravel())
        ok = ~(np.isnan(ra) | np.isnan(dec))
        out = np.full(len(ra), np.nan)
        if ok.any():
            l, b = equ_to_gal(ra[ok], dec[ok])
            out[ok] = np.asarray(arr)[healpix_nest(512, l, b)]
        return out.reshape(X.shape)

    @staticmethod
    def _blur(Z, sigma, weights=None):
        """Gaussian blur (normalized when weights are given); identity without scipy."""
        if sigma < 0.3:
            return Z
        try:
            from scipy.ndimage import gaussian_filter
        except Exception:
            return Z
        if weights is None:
            return gaussian_filter(Z, sigma, mode="nearest")
        num = gaussian_filter(np.where(weights, Z, 0.0), sigma, mode="nearest")
        den = gaussian_filter(weights.astype(np.float64), sigma, mode="nearest")
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(den > 1e-6, num / den, 0.0)

    @staticmethod
    def _resample(Zc, xc, yc, xs, ys):
        """Bilinear resampling of a coarse grid (xc, yc) onto a fine one (xs, ys)."""
        fi = np.clip((ys - yc[0]) / (yc[1] - yc[0]), 0, len(yc) - 1)
        fj = np.clip((xs - xc[0]) / (xc[1] - xc[0]), 0, len(xc) - 1)
        i0 = np.minimum(fi.astype(int), len(yc) - 2)
        j0 = np.minimum(fj.astype(int), len(xc) - 2)
        ti, tj = (fi - i0)[:, None], (fj - j0)[None, :]
        a = Zc[np.ix_(i0, j0)]
        b = Zc[np.ix_(i0, j0 + 1)]
        c = Zc[np.ix_(i0 + 1, j0)]
        d = Zc[np.ix_(i0 + 1, j0 + 1)]
        return (a * (1 - tj) + b * tj) * (1 - ti) + (c * (1 - tj) + d * tj) * ti

    @staticmethod
    def _contour_paths(xs, ys, Z, levels, min_step):
        """Filled contour regions Z >= level as QPainterPaths (holes kept)."""
        try:
            import contourpy
        except Exception:
            return None
        gen = contourpy.contour_generator(xs, ys, np.ascontiguousarray(Z, dtype=np.float64),
                                          fill_type="OuterCode")
        out = []
        for lev in levels:
            pts_list, codes_list = gen.filled(lev, np.inf)
            path = QPainterPath()
            path.setFillRule(Qt.FillRule.OddEvenFill)
            for pts, codes in zip(pts_list, codes_list):
                starts = np.nonzero(codes == 1)[0].tolist() + [len(codes)]
                for a, b in zip(starts[:-1], starts[1:]):
                    ring = pts[a:b]
                    if len(ring) < 3:
                        continue
                    if len(ring) > 8:     # drop vertices closer than min_step to the previous one
                        seg = np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))
                        q = np.floor(np.concatenate([[0.0], np.cumsum(seg)]) / min_step)
                        keep = np.concatenate([[True], np.diff(q) > 0])
                        keep[-1] = True
                        ring = ring[keep]
                        if len(ring) < 3:
                            continue
                    poly = QPolygonF()
                    for u, v in ring.tolist():
                        poly.append(QPointF(u, v))
                    path.addPolygon(poly)
                    path.closeSubpath()
            out.append(path)
        return out

    def _make_lookup(self, xs, ys, Z):
        x00, y00, c = xs[0], ys[0], xs[1] - xs[0]

        def look(x, y):
            i = int(round((y - y00) / c))
            j = int(round((x - x00) / c))
            if 0 <= i < Z.shape[0] and 0 <= j < Z.shape[1]:
                return float(Z[i, j])
            return 0.0
        return look

    def _map_fields(self, want_dust):
        """(xs, ys, cell, H-alpha excess, dust contrast) on the chart, cached per geometry."""
        P = self.p
        key = (round(P.ra, 6), round(P.dec, 6), P.fov, P.projection, P.rotation, P.mirrored,
               tuple(round(v, 3) for v in self.frame), bool(want_dust))
        cache = self.d.__dict__.setdefault("_map_cache", {})
        if key in cache:
            return cache[key]
        ha = self.d.sky_map("halpha")
        dust = self.d.sky_map("dust") if want_dust else None
        x0, y0, x1, y1 = self.frame
        pix_mm = 6.87 / 60.0 * self.mm_per_deg            # one HEALPix pixel on the chart
        sig_bg_mm = 2.0 * self.mm_per_deg                 # local background over ~2 deg
        # fine grid (frame + a little), at a third of a map pixel
        W, H = x1 - x0, y1 - y0
        cell = max(pix_mm / 3.0, 0.15, math.sqrt(W * H / 7.0e5))
        xs, ys = self._grid(2.0 * pix_mm, cell)
        # coarse grid for the backgrounds (wide margin, a quarter of the blur scale)
        mrg = min(3.0 * sig_bg_mm, 2.0 * max(W, H))
        cc = max(sig_bg_mm / 4.0, cell, math.sqrt((W + 2 * mrg) * (H + 2 * mrg) / 2.5e5))
        xc, yc = self._grid(mrg, cc)
        Hx = Cz = Hz = Dz = None
        dark = self.d.dark_map() if want_dust else None
        if dark is not None:
            Dz, cov = self._sample_dark(dark, xs, ys)
            # the 2' map is noisy at its own scale: smooth to ~1.5' before contouring
            Dz = self._blur(Dz, max(1.5 / 60.0 * self.mm_per_deg / cell, 0.6)) + NEB_DUST_LEVEL
            self._drop_dark_specks(Dz, xs, ys, cell)
            if cov.all():
                dust = None                                   # SFD not needed here
        if ha is not None:
            Hz = self._sample(ha, xs, ys)
            okf = np.isfinite(Hz)
            Hz = self._blur(np.where(okf, Hz, 0.0), 0.5 * pix_mm / cell)
            Hc = self._sample(ha, xc, yc)
            okc = np.isfinite(Hc)
            Hb = self._blur(np.minimum(np.where(okc, Hc, 0.0), 400.0), sig_bg_mm / cc, okc)
            Hx = Hz - 0.8 * self._resample(Hb, xc, yc, xs, ys)
        if dust is not None:
            E = self._sample(dust, xs, ys)
            valid = np.isfinite(E) & (E > 0)
            Zl = self._blur(np.log10(np.where(valid, E, 1e-3)), 0.9 * pix_mm / cell, valid)
            Ec = self._sample(dust, xc, yc)
            vc = np.isfinite(Ec) & (Ec > 0)
            bg = self._blur(np.log10(np.where(vc, Ec, 1e-3)), sig_bg_mm / cc, vc)
            Cz = np.where(valid, Zl - self._resample(bg, xc, yc, xs, ys), 0.0)
            Cz = np.where(np.where(valid, E, 0) > 0.25, Cz, 0.0)        # skip faint cirrus
            if Hz is not None:                                        # warm dust of HII regions
                Cz = np.where(Hz > 40.0, np.minimum(Cz, 0.0), Cz)
        if Dz is not None:                                    # Dobashi where it covers the sky
            Cz = Dz if Cz is None else np.where(cov, Dz, Cz)
        res = (xs, ys, cell, Hx, Cz)
        if len(cache) > 6:
            cache.clear()
        cache[key] = res
        return res

    def _sample_dark(self, dark, xs, ys):
        """Dobashi dark-cloud excess (A_J above background + noise, mag; negative below)
        on a grid of chart positions, and where the map covers the sky (|b| <= 70)."""
        A, (b0, db, l0, dl, step, margin, bmax) = dark
        X, Y = np.meshgrid(xs, ys)
        ra, dec = self.proj.inverse(X.ravel(), Y.ravel())
        ok = ~(np.isnan(ra) | np.isnan(dec))
        v = np.full(len(ra), -margin)
        cov = np.zeros(len(ra), dtype=bool)
        if ok.any():
            l, b = equ_to_gal(ra[ok], dec[ok])
            l, b = np.degrees(l), np.degrees(b)
            lw = (l + 180.0) % 360.0 - 180.0
            fi = (b - b0) / db
            fj = (lw - l0) / dl
            i0 = np.clip(np.floor(fi).astype(int), 0, A.shape[0] - 2)
            j0 = np.clip(np.floor(fj).astype(int), 0, A.shape[1] - 2)
            ti = np.clip(fi - i0, 0.0, 1.0)
            tj = np.clip(fj - j0, 0.0, 1.0)
            q = ((A[i0, j0] * (1 - tj) + A[i0, j0 + 1] * tj) * (1 - ti) +
                 (A[i0 + 1, j0] * (1 - tj) + A[i0 + 1, j0 + 1] * tj) * ti)
            inside = np.abs(b) <= bmax - 0.05
            v[ok] = np.where(inside, q * step - margin, -margin)
            cov[ok] = inside
        v = v.reshape(X.shape)
        self._fill_dark_artefacts(v, xs, ys)
        return v, cov.reshape(X.shape)

    # Dobashi specks: away from the Galactic plane the 2' map's noise outlines hundreds
    # of tiny, shallow "clouds" (1300 on a 45 deg field around Polaris). Real globules
    # as small (B68, B335: ~5') are deeper, and catalogued.
    DARK_SPECK_DIAM = 8.0      # arcmin: smaller shapes must prove themselves
    DARK_SPECK_DEPTH = 0.15    # mag of A_J excess that does

    def _drop_dark_specks(self, Dz, xs, ys, cell):
        """Remove, in place, the dark shapes of the Dobashi field Dz (contoured at
        NEB_DUST_LEVEL) that are small, shallow and hold no catalogued dark nebula."""
        try:
            import scipy.ndimage as ndi
        except Exception:
            return
        lab, n = ndi.label(Dz >= NEB_DUST_LEVEL)
        if n == 0:
            return
        idx = np.arange(1, n + 1)
        px_arcmin2 = (cell / self.mm_per_deg * 60.0) ** 2
        diam = 2.0 * np.sqrt(np.bincount(lab.ravel(), minlength=n + 1)[1:] * px_arcmin2 / np.pi)
        depth = ndi.maximum(Dz, lab, idx) - NEB_DUST_LEVEL
        weak = (diam < self.DARK_SPECK_DIAM) & (depth < self.DARK_SPECK_DEPTH)
        if not weak.any():
            return
        # shapes with a catalogued dark nebula in them (or touching it) stay
        ra, dec = self.d.dark_positions()
        if len(ra):
            x, y, th = self.proj.project(ra, dec)
            i = np.round((y - ys[0]) / cell)
            j = np.round((x - xs[0]) / cell)
            ok = (th < self.proj.tmax) & (i >= 0) & (i < lab.shape[0]) & (j >= 0) & (j < lab.shape[1])
            near = ndi.grey_dilation(lab, size=(3, 3))
            for c in np.unique(near[i[ok].astype(int), j[ok].astype(int)]):
                if c > 0:
                    weak[c - 1] = False
        drop = np.concatenate([[False], weak])[lab]
        Dz[drop] = NEB_DUST_LEVEL - 0.05

    def _fill_dark_artefacts(self, v, xs, ys):
        """Fill the map's spurious spots on bright stars (ChartData.dark_artefacts)
        with the background around them, in place on the chart grid v[ys, xs]."""
        ra, dec, rad, fill = self.d.dark_artefacts()
        if not len(ra):
            return
        x, y, th = self.proj.project(ra, dec)
        x0, y0, x1, y1 = self.frame
        near = np.nonzero((th < self.proj.tmax) & np.isfinite(x) & (x > x0 - 50) & (x < x1 + 50)
                          & (y > y0 - 50) & (y < y1 + 50))[0]
        if not len(near):
            return
        # radius on the chart: to a point that far north (or south near the pole)
        ra, dec, rad, fill = ra[near], dec[near], rad[near], fill[near]
        x, y = x[near], y[near]
        ex, ey, _t = self.proj.project(*sky_offset(ra, dec, np.where(dec > 80, 180.0, 0.0), rad))
        r_mm = 1.1 * np.hypot(ex - x, ey - y)                  # the smoothing spreads them
        for k in np.nonzero(np.isfinite(r_mm))[0]:
            i0, i1 = np.searchsorted(ys, [y[k] - r_mm[k], y[k] + r_mm[k]])
            j0, j1 = np.searchsorted(xs, [x[k] - r_mm[k], x[k] + r_mm[k]])
            if i0 >= i1 or j0 >= j1:
                continue
            gy, gx = np.meshgrid(ys[i0:i1], xs[j0:j1], indexing="ij")
            m = (gx - x[k]) ** 2 + (gy - y[k]) ** 2 <= r_mm[k] ** 2
            sub = v[i0:i1, j0:j1]
            sub[m] = np.minimum(sub[m], fill[k])

    # ---- nebulae: one clean profile per nebula ---------------------------------
    @staticmethod
    def _rings_path(rings):
        path = QPainterPath()
        path.setFillRule(Qt.FillRule.WindingFill)
        for ring in rings:
            # one orientation for all: with the winding rule an outline traced the other
            # way round inside another one would otherwise punch a hole in it
            ring = np.asarray(ring)
            if float(np.sum(ring[:-1, 0] * ring[1:, 1] - ring[1:, 0] * ring[:-1, 1])) < 0:
                ring = ring[::-1]
            poly = QPolygonF()
            for u, v in ring.tolist():
                poly.append(QPointF(u, v))
            path.addPolygon(poly)
            path.closeSubpath()
        return path

    def _outline_rings(self, gs):
        """OpenNGC outlines on the chart: {kind: {level: [Nx2 rings]}}."""
        x0, y0, x1, y1 = self.frame
        out = {}
        n = 0
        for o in self.d.outlines:
            ring = o["ring"]
            x, y, th = self.proj.project(ring[:, 0], ring[:, 1])
            if th.max() >= self.proj.tmax:
                continue
            bx0, bx1, by0, by1 = x.min(), x.max(), y.min(), y.max()
            if bx1 < x0 or bx0 > x1 or by1 < y0 or by0 > y1:
                continue
            if max(bx1 - bx0, by1 - by0) < 1.2 * gs:
                continue
            seg = np.hypot(np.diff(x), np.diff(y))
            q = np.floor(np.concatenate([[0.0], np.cumsum(seg)]) / 0.12)
            keep = np.concatenate([[True], np.diff(q) > 0])
            keep[-1] = True
            pts = np.column_stack([x[keep], y[keep]])
            if len(pts) < 4:
                continue
            kind = o["kind"] if o["kind"] in (K_RFN, K_DARK) else K_NEB
            if not self.L.get(self._TYPE_LAYER[kind]):
                continue                 # its nebula type is off: no outline, no name
            out.setdefault(kind, {}).setdefault(min(max(o["level"], 1), 3), []).append(pts)
            n += 1
            if o["key"]:
                self.outlined.add(o["key"])
        self.info["outlines"] = n
        return out

    def _draw_nebulae(self, painter, gs):
        L_eff = self.L
        """Emission, reflection and dark nebulae as filled shapes with a single
        outline each. Sources: OpenNGC outlines (finest), the H-alpha map and the
        dust map. Overlapping shapes of the same kind are merged, so every nebula
        shows one clean profile; inner brightness levels are shaded, not stroked."""
        L, C = L_eff, self.C
        x0, y0, x1, y1 = self.frame
        frame = QPainterPath()
        frame.addRect(QRectF(x0, y0, x1 - x0, y1 - y0))
        rings = self._outline_rings(gs) if L.get("outlines") else {}
        use_maps = L.get("halpha") or L.get("dust")
        have_maps = use_maps and (self.d.sky_map("halpha") is not None or self.d.sky_map("dust") is not None)
        xs = ys = Hx = Cz = None
        step = 0.15
        if have_maps:
            xs, ys, cell, Hx, Cz = self._map_fields(bool(L.get("dust")))
            step = max(0.12, 0.5 * cell)

        def level_paths(kind):
            """One region per kind: the standard-brightness outline (level 2) of each
            object, or its only one. No inner isophotes."""
            lv = rings.get(kind, {})
            if not lv:
                return []
            k = max(lv)                         # the brightest (tightest) outline
            return [self._rings_path(lv[k])]

        e_out = level_paths(K_NEB)
        r_out = level_paths(K_RFN)
        d_out = level_paths(K_DARK)
        e_out_union = e_out[0].simplified() if e_out else QPainterPath()
        r_out_union = r_out[0].simplified() if r_out else QPainterPath()

        ha_paths = []
        if Hx is not None and L.get("halpha"):
            ha_paths = self._contour_paths(xs, ys, Hx, [NEB_HA_LEVEL], step) or []
            if ha_paths:
                self.ha_lookup = self._make_lookup(xs, ys, Hx)
        dust_paths = []
        if Cz is not None and L.get("dust"):
            dust_paths = self._contour_paths(xs, ys, Cz, [NEB_DUST_LEVEL], step) or []
            if dust_paths:
                self.dust_lookup = self._make_lookup(xs, ys, Cz)

        # full extent of each family (one outline per family region)
        e_total = e_out_union
        if ha_paths:
            e_total = ha_paths[0].united(e_out_union) if not e_out_union.isEmpty() else ha_paths[0]
        e_total = e_total.intersected(frame)
        d_total = QPainterPath()
        if dust_paths:
            d_total = dust_paths[0]
        if d_out:
            d_total = d_total.united(d_out[0].simplified()) if not d_total.isEmpty() else d_out[0].simplified()
        if not d_total.isEmpty():
            d_total = d_total.intersected(frame).subtracted(e_total)
        r_total = r_out_union.intersected(frame).subtracted(e_total) if not r_out_union.isEmpty() else r_out_union
        # kept for the labels: every region drawn here gets a name if a catalog has one
        self._neb_regions = [(K_NEB, e_total), (K_DARK, d_total), (K_RFN, r_total)]

        def shade(paths, color, alpha, clip):
            if not paths:
                return
            painter.save()
            painter.setClipPath(clip)
            fc = QColor(color)
            fc.setAlpha(alpha)
            for pth in paths:
                painter.fillPath(pth, QBrush(fc))
            painter.restore()

        def shade_levels(lv, color, clip):
            """Inner brightness levels of the outlined nebulae, shaded one step darker
            per level and never stroked. Without this the outlines only joined the
            family fill, so inside a large H-alpha region (NGC 6334 in the Scorpius
            complex, where the whole chart is above the contour) their shape vanished."""
            if not lv or clip.isEmpty():
                return
            for k in sorted(lv):
                shade([self._rings_path(lv[k])], color, 20, clip)

        def outline(path, color, alpha, width, dashed=False):
            if path.isEmpty():
                return
            sc = QColor(color)
            sc.setAlpha(alpha)
            pen = QPen(sc, width)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            if dashed:
                pen.setDashPattern([3.0, 2.0])
            painter.save()
            painter.setClipRect(QRectF(x0, y0, x1 - x0, y1 - y0))
            painter.strokePath(path, pen)
            painter.restore()

        e_stroke, e_fill = C["halpha"]
        d_stroke, d_fill = C["dust"]
        r_stroke, r_fill = C["reflection"]
        # dark nebulae: below everything, never over an emission region
        if not d_total.isEmpty():
            self.kinds_drawn.add(K_DARK)
            shade([d_total], d_fill, 40, frame)
            outline(d_total, d_stroke, 110, 0.10 * gs, dashed=True)
        # emission: map levels outside the outlined objects, outline levels inside
        if not e_total.isEmpty():
            self.kinds_drawn.add(K_NEB)
            clip_out = frame.subtracted(e_out_union) if not e_out_union.isEmpty() else frame
            shade([e_total], e_fill, 45, frame)
            shade_levels(rings.get(K_NEB, {}), e_fill, e_total)
            outline(e_total, e_stroke, 150, 0.12 * gs)
        if not r_total.isEmpty():
            self.kinds_drawn.add(K_RFN)
            shade([r_total], r_fill, 45, frame)
            shade_levels(rings.get(K_RFN, {}), r_fill, r_total)
            outline(r_total, r_stroke, 150, 0.12 * gs)

    # ---- grid ----------------------------------------------------------------
    def _grid_steps(self):
        span = max(min(self.fov_w, self.fov_h), 1e-3)
        dec_c = [30, 20, 10, 5, 2, 1, 0.5, 1 / 3, 1 / 6, 1 / 12, 1 / 30, 1 / 60, 1 / 120, 1 / 360]
        dstep = next((s for s in dec_c if s <= span / 4.0), dec_c[-1])
        ra_c = [30, 15, 10, 5, 2.5, 1.25, 0.5, 0.25, 0.125, 1 / 12, 1 / 24, 1 / 48, 1 / 240]
        target = dstep / max(math.cos(self.p.dec * D2R), 0.05)
        rstep = min(ra_c, key=lambda s: abs(math.log(s / target)))
        return dstep, rstep

    @staticmethod
    def _ra_label(ra, step):
        sec = int(round((ra % 360.0) * 240.0)) % 86400
        h, m, s = sec // 3600, (sec % 3600) // 60, sec % 60
        runs = [(f"{h}", False), ("h", True)]
        if step < 15 or m or s:
            runs += [(f"{m:02d}", False), ("m", True)]
        if step < 0.25 or s:
            runs += [(f"{s:02d}", False), ("s", True)]
        return runs

    @staticmethod
    def _dec_label(dec, step):
        asec = int(round(abs(dec) * 3600.0))
        d, m, s = asec // 3600, (asec % 3600) // 60, asec % 60
        sg = "+" if dec > 0 else ("−" if dec < 0 else "")
        t = f"{sg}{d}°"
        if step < 1 or m or s:
            t += f"{m:02d}′"
        if step < 1 / 60 or s:
            t += f"{s:02d}″"
        return [(t, False)]

    def _draw_grid(self, painter, gs):
        dstep, rstep = self._grid_steps()
        col, w = self.C["grid"], 0.13 * gs
        if not self.p.marks("grid"):
            col = QColor(0, 0, 0, 0)          # invisible lines, labels still computed
        pad = dstep
        dlo = max(-90.0, self.dec_lo - pad)
        dhi = min(90.0, self.dec_hi + pad)
        full = (self.ra_hi - self.ra_lo) >= 359.9
        # parallels
        k0, k1 = math.ceil(dlo / dstep - 1e-9), math.floor(dhi / dstep + 1e-9)
        for k in range(k0, k1 + 1):
            dec = k * dstep
            if abs(dec) >= 90.0 - 1e-9:
                continue
            if full:
                ra = np.linspace(0, 360, 721)
            else:
                ra = np.linspace(self.ra_lo - rstep, self.ra_hi + rstep, 241)
            cr = []
            self._stroke_sky(painter, ra, np.full_like(ra, dec), col, w, crossings=cr, tag=None)
            lab = self._dec_label(dec, dstep)
            for _t, cx, cy in cr:
                self.edge_labels.append((cx, cy, lab))
        # meridians
        if full:
            ras = np.arange(0.0, 360.0 - 1e-9, rstep)
        else:
            k0 = math.ceil((self.ra_lo - rstep) / rstep)
            k1 = math.floor((self.ra_hi + rstep) / rstep)
            ras = np.arange(k0, k1 + 1) * rstep
        cap = 90.0 - min(10.0, 4.0 * dstep)
        for ra in ras:
            major = abs((ra / 30.0) - round(ra / 30.0)) < 1e-9
            lo, hi = dlo, dhi
            if not major and rstep < 30:
                lo, hi = max(lo, -cap), min(hi, cap)
            if hi <= lo:
                continue
            dec = np.linspace(lo, hi, 181)
            cr = []
            self._stroke_sky(painter, np.full_like(dec, ra), dec, col, w, crossings=cr, tag=None)
            lab = self._ra_label(ra, rstep)
            for _t, cx, cy in cr:
                self.edge_labels.append((cx, cy, lab))

    def _draw_edge_labels(self, painter, ts, gs):
        if self._match is not None:
            return                              # no margin around a matched image
        x0, y0, x1, y1 = self.frame
        size = 2.1 * ts
        tick = 0.9 * gs
        placed = []
        pen = QPen(QColor(self.C["frame"]), 0.18 * gs)
        pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        painter.setPen(pen)
        eps = 1e-4
        for cx, cy, lab in self.edge_labels:
            w = self.T.width(lab, size)
            h = size * 0.74
            if abs(cy - y0) < eps:
                bx, by = cx - w / 2, y0 - tick - 0.5
                t = (cx, y0, cx, y0 - tick)
            elif abs(cy - y1) < eps:
                bx, by = cx - w / 2, y1 + tick + 0.5 + h
                t = (cx, y1, cx, y1 + tick)
            elif abs(cx - x0) < eps:
                bx, by = x0 - tick - 0.5 - w, cy + h / 2
                t = (x0, cy, x0 - tick, cy)
            elif abs(cx - x1) < eps:
                bx, by = x1 + tick + 0.5, cy + h / 2
                t = (x1, cy, x1 + tick, cy)
            else:
                continue
            r = (bx - 0.6, by - h - 0.4, bx + w + 0.6, by + 0.4)
            if r[0] < 0.5 or r[2] > self.pw - 0.5 or r[1] < 0.5 or r[3] > self.ph - 0.5:
                continue
            if any(o[0] < r[2] and o[2] > r[0] and o[1] < r[3] and o[3] > r[1] for o in placed):
                continue
            placed.append(r)
            painter.setPen(pen)
            painter.drawLine(QPointF(t[0], t[1]), QPointF(t[2], t[3]))
            self.T.draw(painter, bx, by, lab, size, self.C["text"])

    # ---- constellations ------------------------------------------------------
    def _draw_connames(self, painter, ts):
        x0, y0, x1, y1 = self.frame
        size = float(np.clip(self.mm_per_deg * 0.9, 3.0, 6.5)) * ts
        placed = []
        drawn = set()
        for cid, (name, ra, dec, _rk) in sorted(self.d.con_names.items(), key=lambda kv: kv[1][3]):
            px, py, th = self.proj.project(ra, dec)
            px, py = float(px), float(py)
            if th >= self.proj.tmax or not self.inside(px, py):
                continue
            txt = name.upper()
            w = self.T.width(txt, size)
            if w > (x1 - x0) * 0.8:
                continue
            bx = min(max(px - w / 2, x0 + 1.0), x1 - 1.0 - w)
            by = min(max(py + size * 0.36, y0 + size), y1 - 1.0)
            r = (bx, by - size * 0.8, bx + w, by + size * 0.1)
            if any(o[0] < r[2] and o[2] > r[0] and o[1] < r[3] and o[3] > r[1] for o in placed):
                continue
            placed.append(r)
            drawn.add(cid[:3])
            got = self._edited_conname(cid, bx, by, txt, size)
            if got is not None:
                self.T.draw(painter, got[0], got[1], got[2], size, self.C["conname"])
        # constellations that fill part of the chart but whose usual name position is off
        # it (narrow fields, or a chart across a border): name them inside their own area
        try:
            self._draw_area_connames(painter, size, placed, drawn)
        except Exception as e:
            self.log(f"Constellation names by area not drawn: {e}")

    def _edited_conname(self, cid, bx, by, txt, size):
        """A constellation name where the user may have moved, rewritten or hidden it:
        (x, y, text) to draw, or None. The offset is from its usual place."""
        key = f"c|{cid}"
        ed = (self.p.label_edits or {}).get(key) or {}
        if ed.get("hide"):
            self.label_hidden.append((key, str(ed.get("text") or txt)))
            return None
        text = str(ed.get("text") or txt)
        x, y = bx + float(ed.get("dx", 0.0)), by + float(ed.get("dy", 0.0))
        w = self.T.width(text, size)
        self.label_boxes.append(dict(key=key, box=(x, y - size * 0.74, x + w, y), x=bx, y=by, rad=0.0,
                                     lx=x, ly=y, text=text, auto_text=txt, leader=False,
                                     can_lead=False, edited=bool(ed)))
        return x, y, text

    @staticmethod
    def _pip(px, py, qx, qy):
        """Even-odd point-in-polygon test of many points against one closed ring."""
        inside = np.zeros(len(px), dtype=bool)
        x1, y1, x2, y2 = qx[:-1], qy[:-1], qx[1:], qy[1:]
        for a in range(0, len(x1), 400):
            s = slice(a, a + 400)
            ya, yb, xa, xb = y1[s][None, :], y2[s][None, :], x1[s][None, :], x2[s][None, :]
            Py = py[:, None]
            cond = (ya > Py) != (yb > Py)
            with np.errstate(divide="ignore", invalid="ignore"):
                xi = xa + (Py - ya) * (xb - xa) / (yb - ya)
            inside ^= (np.count_nonzero(cond & (px[:, None] < xi), axis=1) % 2).astype(bool)
        return inside

    def con_membership(self, nx=72, ny=48):
        """Constellation of each point of a grid over the chart frame.
        Returns (xs, ys, labels (index into ids or -1), ids)."""
        x0, y0, x1, y1 = self.frame
        gx, gy = np.meshgrid(np.linspace(x0, x1, nx), np.linspace(y0, y1, ny))
        gx, gy = gx.ravel(), gy.ravel()
        ra, dec = self.proj.inverse(gx, gy)
        ok = np.isfinite(ra) & np.isfinite(dec)
        lab = np.full(len(gx), -1, dtype=np.int32)
        if not ok.any():
            return gx, gy, lab, []
        ra0, dec0 = float(self.proj.ra0) * R2D, float(self.proj.dec0) * R2D
        s0, c0 = math.sin(dec0 * D2R), math.cos(dec0 * D2R)
        ids = []
        n_ok = int(np.count_nonzero(ok))
        sub = np.full(n_ok, -1, dtype=np.int32)
        dense = getattr(self.d, "_con_dense", None)
        if dense is None:
            # each border ring in the stereographic plane around its own mean direction,
            # where the constellation (smaller than a hemisphere) is the ring's inside
            dense = []
            for cid, rr in self.d.con_polys.items():
                for ring in rr:
                    ring = np.asarray(ring, dtype=np.float64)
                    if len(ring) < 3:
                        continue
                    if np.any(ring[0] != ring[-1]):
                        ring = np.vstack([ring, ring[:1]])
                    r1, d1 = self._densify(ring, 0.5)
                    v = np.vstack([np.cos(d1 * D2R) * np.cos(r1 * D2R), np.cos(d1 * D2R) * np.sin(r1 * D2R),
                                   np.sin(d1 * D2R)])
                    m = v.mean(axis=1)
                    m /= np.linalg.norm(m)
                    e = np.cross([0.0, 0.0, 1.0], m)
                    if np.linalg.norm(e) < 1e-9:
                        e = np.array([0.0, 1.0, 0.0])
                    e /= np.linalg.norm(e)
                    nn = np.cross(m, e)
                    k = 2.0 / (1.0 + m @ v)
                    rad = float(np.arccos(np.clip((m @ v).min(), -1.0, 1.0)))
                    dense.append((cid, v, m, e, nn, k * (e @ v), k * (nn @ v), rad))
            self.d._con_dense = dense
        cv = np.array([c0 * math.cos(ra0 * D2R), c0 * math.sin(ra0 * D2R), s0])
        pv = np.vstack([np.cos(dec[ok] * D2R) * np.cos(ra[ok] * D2R),
                        np.cos(dec[ok] * D2R) * np.sin(ra[ok] * D2R), np.sin(dec[ok] * D2R)])
        fr = float(np.arccos(np.clip((cv @ pv).min(), -1.0, 1.0)))      # chart radius on the sky

        def plane(u, m, e, nn):
            k = 2.0 / np.maximum(1.0 + m @ u, 1e-6)
            return k * (e @ u), k * (nn @ u)

        for cid, v, m, e, nn, qx, qy, rad in dense:
            dm = float(np.arccos(np.clip(m @ cv, -1.0, 1.0)))
            if dm > rad + fr + 0.01:
                continue                                   # too far to reach the chart
            near = float(np.arccos(np.clip((cv @ v).max(), -1.0, 1.0)))
            if near > fr + 0.01:
                # its border stays off the chart: all of the chart is in it, or none
                cx_, cy_ = plane(cv[:, None], m, e, nn)
                if not self._pip(cx_, cy_, qx, qy)[0]:
                    continue
                ins = sub < 0
            else:
                ux, uy = plane(pv, m, e, nn)
                ins = self._pip(ux, uy, qx, qy) & (sub < 0)
            if ins.any():
                if cid not in ids:
                    ids.append(cid)
                sub[ins] = ids.index(cid)
        lab[np.nonzero(ok)[0]] = sub
        return gx, gy, lab, ids

    def _draw_area_connames(self, painter, size, placed, drawn):
        x0, y0, x1, y1 = self.frame
        nx, ny = 72, 48
        gx, gy, lab, ids = self.con_membership(nx, ny)
        if not ids:
            return
        self.info["constellations"] = [self.d.con_names.get(c, (c,))[0] for c in ids]
        total = max(int(np.count_nonzero(lab >= 0)), 1)
        W, H = x1 - x0, y1 - y0

        def at(xs, ys):                    # constellation index at chart points
            i = np.clip(np.round((np.asarray(xs) - x0) / W * (nx - 1)), 0, nx - 1).astype(int)
            j = np.clip(np.round((np.asarray(ys) - y0) / H * (ny - 1)), 0, ny - 1).astype(int)
            return lab[j * nx + i]

        order = sorted(range(len(ids)), key=lambda n: -np.count_nonzero(lab == n))
        for n in order:
            cid = ids[n]
            if cid[:3] in drawn:
                continue
            sel = lab == n
            if np.count_nonzero(sel) / total < 0.06:
                continue                   # only a sliver of it on the chart
            name = self.d.con_names.get(cid, (cid,))[0]
            if (cid[:3] + "2") in self.d.con_names:
                name = name.split(" ")[0]            # Serpens
            txt = name.upper()
            sz = size
            w = self.T.width(txt, sz)
            if w > W * 0.8:
                sz *= W * 0.8 / w
                w = self.T.width(txt, sz)
            h = sz * 0.8
            cxr = float(gx[sel].mean())
            best = None
            # along the top and bottom edges first (the centre holds the target), then inside
            rows = [(y0 + 2.2 + h, 0), (y1 - 2.0, 0), (y0 + H * 0.3 + h / 2, 1),
                    (y0 + H * 0.7 + h / 2, 1), (y0 + H * 0.5 + h / 2, 2)]
            xs_c = np.linspace(x0 + 1.2, x1 - 1.2 - w, 48)
            for by, pen in rows:
                for bx in xs_c:
                    r = (bx, by - h, bx + w, by + sz * 0.1)
                    if any(o[0] < r[2] and o[2] > r[0] and o[1] < r[3] and o[3] > r[1] for o in placed):
                        continue
                    sx, sy = np.meshgrid(np.linspace(r[0], r[2], 6), np.linspace(r[1], r[3], 3))
                    frac = float(np.mean(at(sx.ravel(), sy.ravel()) == n))
                    if frac < 0.6:
                        continue
                    key = (frac < 0.999, pen, abs(bx + w / 2 - cxr) / W)
                    if best is None or key < best[0]:
                        best = (key, bx, by, r)
            if best is None:
                continue
            _k, bx, by, r = best
            placed.append(r)
            drawn.add(cid[:3])
            self.placer.add(r, ("c", cid), hard=False)
            got = self._edited_conname(cid, bx, by, txt, sz)
            if got is not None:
                # a little darker than the usual names: these often sit over the Milky Way
                self.T.draw(painter, got[0], got[1], got[2], sz, QColor(self.C["conname"]).darker(145).name())

    def _draw_conlines(self, painter, stars, gs):
        # star radii lookup so that lines stop short of the star discs
        cell = 2.0
        grid = {}
        big = np.nonzero(stars["r"] > 0.3)[0]
        for i in big:
            grid.setdefault((int(stars["x"][i] // cell), int(stars["y"][i] // cell)), []).append(i)

        def radius_at(px, py):
            best, bd = 0.0, 0.9
            ci, cj = int(px // cell), int(py // cell)
            for a in (ci - 1, ci, ci + 1):
                for b in (cj - 1, cj, cj + 1):
                    for i in grid.get((a, b), ()):
                        dd = math.hypot(stars["x"][i] - px, stars["y"][i] - py)
                        if dd < bd:
                            bd, best = dd, float(stars["r"][i])
            return best

        path = QPainterPath()
        x0, y0, x1, y1 = self.frame
        for ln in self.d.con_lines:
            x, y, th = self.proj.project(ln[:, 0], ln[:, 1])
            for k in range(len(x) - 1):
                if th[k] >= self.proj.tmax or th[k + 1] >= self.proj.tmax:
                    continue
                xa, ya, xb, yb = float(x[k]), float(y[k]), float(x[k + 1]), float(y[k + 1])
                ln_len = math.hypot(xb - xa, yb - ya)
                if ln_len < 1e-6 or ln_len > 4 * max(self.pw, self.ph):
                    continue
                ga = (radius_at(xa, ya) + 0.55 * gs) if self.inside(xa, ya) else 0.0
                gb = (radius_at(xb, yb) + 0.55 * gs) if self.inside(xb, yb) else 0.0
                if ga + gb >= ln_len:
                    continue
                ux, uy = (xb - xa) / ln_len, (yb - ya) / ln_len
                c = _clip_seg(xa + ux * ga, ya + uy * ga, xb - ux * gb, yb - uy * gb, x0, y0, x1, y1)
                if c is None:
                    continue
                path.moveTo(c[0], c[1])
                path.lineTo(c[2], c[3])
        pen = QPen(QColor(self.C["line"]), 0.26 * gs)
        pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        painter.strokePath(path, pen)

    # ---- stars ---------------------------------------------------------------
    def _star_radius(self, mag):
        P = self.p
        rmin, rmax = P.star_min / 2.0 * P.graphics_scale, P.star_max / 2.0 * P.graphics_scale
        mref = max(-1.5, self.star_mag - 9.5)
        t = np.clip((self.star_mag - np.asarray(mag, dtype=np.float64)) / max(self.star_mag - mref, 1e-6), 0, 1)
        return rmin + (rmax - rmin) * t ** 1.35

    def _select_stars(self):
        d, L = self.d, self.p.layers
        empty = dict(x=np.zeros(0), y=np.zeros(0), r=np.zeros(0), mag=np.zeros(0), ci=np.zeros(0),
                     idx=np.zeros(0, dtype=int))
        if not L.get("stars") and not L.get("gaia"):
            return empty
        P = self.p
        density_auto = P.star_mag_auto
        final_mag = self.star_mag
        m = d.s_mag <= self.star_mag
        if not L.get("stars"):
            # Gaia only: keep no bright-catalog star, but let Gaia fill the whole range
            m = np.zeros(len(d.s_mag), dtype=bool)
        idx = np.nonzero(m)[0]
        x, y, th = self.proj.project(d.s_ra[idx], d.s_dec[idx])
        keep = self.inside(x, y) & (th < self.proj.tmax)
        idx, x, y = idx[keep], x[keep], y[keep]
        mag = d.s_mag[idx].astype(np.float64)
        ci = d.s_ci[idx].astype(np.float64)
        if L.get("gaia") and self.star_mag > GAIA_MIN_MAG:
            g = self._query_gaia(x, y)
            if g is not None and len(g[0]):
                gx, gy, gm, gsid = g
                gci = np.full(len(gx), np.nan)
                if self.p.colored_stars and not self.p.black_white:
                    gci = self.d.xp_colors(gsid, gm)
                    n_xp = int(np.count_nonzero(~np.isnan(gci)))
                    miss = np.isnan(gci)
                    if self.p.online_colors and miss.any():
                        try:
                            gci[miss] = self.d.bprp_colors(gsid[miss])
                            miss = np.isnan(gci)
                            want = self.d.bprp_missing(gsid[miss], gm[miss]) if miss.any() else {}
                            if want and len(want) <= 48:
                                if self.wait_online:
                                    n = self.d.fetch_bprp(want)
                                    self.log(f"Gaia archive: colours for {n} stars downloaded")
                                    gci[miss] = self.d.bprp_colors(gsid[miss])
                                else:
                                    self.info["bprp_pending"] = want
                        except Exception as e:
                            self.log(f"Online Gaia colours not available: {e}")
                    self.info["gaia_xp"] = n_xp
                self.info["gaia"] = len(gx)
                self.info["gaia_colored"] = int(np.count_nonzero(~np.isnan(gci)))
                x = np.concatenate([x, gx])
                y = np.concatenate([y, gy])
                mag = np.concatenate([mag, gm])
                ci = np.concatenate([ci, gci])
                idx = np.concatenate([idx, np.full(len(gx), -1, dtype=idx.dtype)])
        if density_auto:
            x0, y0, x1, y1 = self.frame
            # the limit comes from the field of view; the density is only a ceiling for
            # very rich fields (Milky Way star clouds), so the chart never gets crowded
            n_target = max(30, int(P.star_density * (x1 - x0) * (y1 - y0) / 100.0))
            srt = np.sort(mag)
            final_mag = float(srt[n_target - 1]) if len(srt) > n_target else self.star_mag
            final_mag = float(np.clip(final_mag, 3.0, 17.0))
            sel = mag <= final_mag
            x, y, mag, ci, idx = x[sel], y[sel], mag[sel], ci[sel], idx[sel]
            self.star_mag = final_mag
            if P.dso_mag_auto:
                self.dso_mag = min(self.star_mag + 3.5, 20.0)
            if "gaia" in self.info:
                self.info["gaia"] = int(np.count_nonzero(idx < 0))
        rad = self._star_radius(mag)
        hyg = idx >= 0
        if hyg.any() and (~hyg).any():
            try:
                from scipy.spatial import cKDTree
                big = hyg & (rad > 0.25)
                if big.any():
                    tree = cKDTree(np.column_stack([x[big], y[big]]))
                    dist, j = tree.query(np.column_stack([x[~hyg], y[~hyg]]))
                    covered = dist < rad[big][j] * 1.15 + 0.08
                    drop = np.zeros(len(x), dtype=bool)
                    drop[np.nonzero(~hyg)[0][covered]] = True
                    x, y, mag, ci, idx, rad = x[~drop], y[~drop], mag[~drop], ci[~drop], idx[~drop], rad[~drop]
            except Exception:
                pass
        order = np.argsort(-mag, kind="stable")       # faint first, bright on top
        x, y, mag, ci, idx, rad = x[order], y[order], mag[order], ci[order], idx[order], rad[order]
        return dict(x=x, y=y, r=rad, mag=mag, ci=ci, idx=idx)

    def _marked_stars(self, s):
        P = self.p
        keep = np.ones(len(s["x"]), dtype=bool)
        if not P.marks("stars"):
            keep &= s["idx"] < 0
        if not P.marks("gaia"):
            keep &= s["idx"] >= 0
        return {k: v[keep] for k, v in s.items()}

    def _gaia_dir(self):
        return gaia_library_dir()

    def _query_gaia(self, hx, hy):
        """Stars fainter than GAIA_MIN_MAG from the local Gaia library, minus
        the ones already supplied by the bright-star catalog. Narrow fields are
        read straight from the library; wide fields use the all-sky cache."""
        gdir = self._gaia_dir()
        if gdir is None:
            return None
        glo, ghi = (GAIA_MIN_MAG if self.p.layers.get("stars") else -5.0), self.star_mag
        area = (self.dec_hi - self.dec_lo) * min(360.0, self.ra_hi - self.ra_lo) * max(
            math.cos(self.p.dec * D2R), 0.05)
        t0 = time.time()
        if self.all_sky or area > 250.0:
            g = self.d.gaia_bright(gdir)
            if g is None:
                return None
            if ghi > GAIA_CACHE_MAG:
                self.info["gaia_capped"] = True
                self.log(f"Wide field: Gaia stars limited to G = {GAIA_CACHE_MAG}.")
            ra, dec, mg, sid = g
            sel = (mg >= glo) & (mg <= ghi)
            if not self.all_sky:
                sel &= (dec >= self.dec_lo - 0.5) & (dec <= self.dec_hi + 0.5)
            ra, dec, mg, sid = ra[sel], dec[sel], mg[sel].astype(np.float64), sid[sel]
        else:
            ra_lo, ra_hi = (0.0, 360.0) if (self.ra_hi - self.ra_lo) >= 359.9 else (self.ra_lo, self.ra_hi)
            ra, dec, mg, sid = gaia_box(ra_lo, ra_hi, self.dec_lo, self.dec_hi, glo, ghi)
            if not len(ra):
                return np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int64)
        x, y, th = self.proj.project(ra, dec)
        keep = self.inside(x, y) & (th < self.proj.tmax)
        x, y, mg, sid = x[keep], y[keep], mg[keep], sid[keep]
        # drop Gaia sources that coincide with a bright-catalog star on the chart
        if len(hx) and len(x):
            tol = max(0.10, 5.0 / 3600.0 * self.mm_per_deg)
            cell = tol * 2.0
            big = 1 << 20
            hi_ = np.floor(hx / cell).astype(np.int64)
            hj_ = np.floor(hy / cell).astype(np.int64)
            occ = np.unique(np.concatenate([(hi_ + di) * big + (hj_ + dj)
                                            for di in (-1, 0, 1) for dj in (-1, 0, 1)]))
            gk = np.floor(x / cell).astype(np.int64) * big + np.floor(y / cell).astype(np.int64)
            sel = ~np.isin(gk, occ)
            x, y, mg, sid = x[sel], y[sel], mg[sel], sid[sel]
        if len(x) > 80000:
            o = np.argsort(mg)[:80000]
            x, y, mg, sid = x[o], y[o], mg[o], sid[o]
            self.log("Gaia layer limited to the 80000 brightest stars in the field.")
        self.log(f"Gaia (local): {len(x)} stars in {time.time() - t0:.1f} s")
        return x, y, mg, sid

    def _double_flags(self, s):
        """Which of the drawn stars are the primary of a double star (WDS): a pair
        within 12" whose primary magnitude matches the star's. Only the pairs a small
        telescope splits whose companion is bright enough to be drawn on this chart
        count, so a wide field marks the showpieces and a narrow one the faint pairs."""
        d = self.d
        n = len(s["x"])
        out = np.zeros(n, dtype=bool)
        if getattr(d, "w_ra", None) is None:
            idx = s["idx"]
            ok = idx >= 0
            out[ok] = d.s_dbl[idx[ok]]          # fallback: HYG multiple systems
            return out
        if not n:
            return out
        x, y, th = self.proj.project(d.w_ra, d.w_dec)
        ok = self.inside(x, y) & (th < self.proj.tmax)
        if getattr(d, "w_sep", None) is not None:
            ok &= ((d.w_sep >= d.DOUBLE_MIN_SEP)
                   & (d.w_mag2 <= float(self.star_mag) + d.DOUBLE_MAG2_MARGIN))
        if not ok.any():
            return out
        try:
            from scipy.spatial import cKDTree
        except Exception:
            return out
        wx, wy, wm = x[ok], y[ok], d.w_mag[ok]
        tol = 12.0 / 3600.0 * self.mm_per_deg
        tree = cKDTree(np.column_stack([wx, wy]))
        for i, js in enumerate(tree.query_ball_point(np.column_stack([s["x"], s["y"]]), tol)):
            if js and np.any(np.abs(wm[js] - s["mag"][i]) < 1.5):
                out[i] = True
        return out

    _BG_PX_PER_MM = 3.0

    def _background_image(self, gs):
        """The map's background (map colour, Milky Way, nebulae) without lines, stars
        or labels, at a few pixels per mm: what lies under every star, for halos that
        take the background colour."""
        k = self._BG_PX_PER_MM
        w, h = max(int(self.pw * k) + 1, 1), max(int(self.ph * k) + 1, 1)
        img = QImage(w, h, QImage.Format.Format_RGB32)
        img.fill(QColor(self.C["map"]))
        p = QPainter(img)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            p.scale(k, k)
            p.setPen(Qt.PenStyle.NoPen)
            if self.p.marks("milkyway"):
                self._draw_milkyway(p)
            L = self.L
            if L.get("dust") or L.get("halpha") or L.get("outlines"):
                # same state as for the chart itself (the second pass finds the same shapes)
                keep = (self.ha_lookup, self.dust_lookup, set(self.outlined), list(self._neb_regions),
                        self.info.get("outlines", 0))
                self._draw_nebulae(p, gs)
                (self.ha_lookup, self.dust_lookup, self.outlined, self._neb_regions,
                 self.info["outlines"]) = keep
        finally:
            p.end()
        return img

    def _halo_color_at(self, x, y, cache):
        """Background colour under a star (see _background_image)."""
        img = self._bg_image
        k = self._BG_PX_PER_MM
        i = min(max(int(x * k), 0), img.width() - 1)
        j = min(max(int(y * k), 0), img.height() - 1)
        rgb = img.pixel(i, j)
        c = cache.get(rgb)
        if c is None:
            c = cache[rgb] = QColor.fromRgb(rgb)
        return c

    def _bg_color_box(self, x0, y0, x1, y1, cache):
        """Mean background colour over a box (a label): its outline then blends into
        the Milky Way or a nebula instead of showing as a dark or light blotch."""
        r = g = b = 0
        n = 0
        for fy in (0.15, 0.5, 0.85):
            for fx in (0.0, 0.25, 0.5, 0.75, 1.0):
                c = self._halo_color_at(x0 + fx * (x1 - x0), y0 + fy * (y1 - y0), cache)
                r += c.red(); g += c.green(); b += c.blue()
                n += 1
        return QColor(round(r / n), round(g / n), round(b / n))

    def _draw_stars(self, painter, s, gs):
        P, C, d = self.p, self.C, self.d
        L = P.layers
        n = len(s["x"])
        if n == 0:
            return
        halo_w = P.halo_width * gs
        hc = QColor(C["halo"])
        if not P.halo_map_bg:
            hc.setAlpha(int(P.halo_alpha))
        halo = QBrush(hc)
        have_bg = getattr(self, "_bg_image", None) is not None
        local = have_bg and P.halo_map_bg
        halo_cache, halo_brushes = {}, {}
        outline_pen = None
        if P.outlined_stars:
            outline_pen = QPen(QColor(P.star_outline_color), P.star_outline_width * gs)
        mark_var, mark_dbl = P.marks("variable"), P.marks("double")
        dbl_flags = self._double_flags(s) if mark_dbl else None
        self._gs_last = gs
        brushes = {}
        var_rings = []
        painter.setPen(Qt.PenStyle.NoPen)
        X, Y, Rr, CI, IDX = s["x"], s["y"], s["r"], s["ci"], s["idx"]
        # the star colours are mid tones made for a light background; on a dark one
        # (the map, or what lies under the star) they are drawn lighter
        adapt = not P.black_white and not P.overlay
        map_dark = QColor(C["map"]).lightnessF() < 0.45
        for i in range(n):
            x, y, r = float(X[i]), float(Y[i]), float(Rr[i])
            col = star_color(float(CI[i])) if (P.colored_stars and not P.black_white) else C["star_none"]
            if adapt:
                dark = (self._halo_color_at(x, y, halo_cache).lightnessF() < 0.45) if have_bg else map_dark
                if dark:
                    col = star_color_on_dark(col)
            b = brushes.get(col)
            if b is None:
                b = brushes[col] = QBrush(QColor(col))
            hi = int(IDX[i])
            is_var = mark_var and hi >= 0 and bool(d.s_var_mark[hi])
            is_dbl = dbl_flags is not None and bool(dbl_flags[i])
            if P.halos and local:
                # the halo takes the colour under the star (Milky Way, nebula...)
                hc = self._halo_color_at(x, y, halo_cache)
                halo = halo_brushes.get(hc.rgb())
                if halo is None:
                    halo = halo_brushes[hc.rgb()] = QBrush(hc)
            if is_dbl:
                self.has_dbl = True
                ext = r + 0.75 * gs
                if P.halos:
                    painter.setPen(QPen(hc, 0.18 * gs + 2 * halo_w))
                    painter.drawLine(QPointF(x - ext, y), QPointF(x + ext, y))
                painter.setPen(QPen(QColor(col), 0.18 * gs))
                painter.drawLine(QPointF(x - ext, y), QPointF(x + ext, y))
                painter.setPen(Qt.PenStyle.NoPen)
            if is_var:
                self.has_var = True
                var_rings.append((x, y, r, col))
            if P.halos:
                painter.setBrush(halo)
                painter.drawEllipse(QPointF(x, y), r + halo_w, r + halo_w)
            painter.setBrush(b)
            if outline_pen is not None:
                painter.setPen(outline_pen)
            painter.drawEllipse(QPointF(x, y), r, r)
            if outline_pen is not None:
                painter.setPen(Qt.PenStyle.NoPen)
        # variable stars: a ring around the star, on top of the neighbouring stars
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for x, y, r, col in var_rings:
            rr = max(r + max(halo_w, 0.08) + 0.30 * gs, 0.55 * gs)
            w = 0.13 * gs
            painter.setPen(QPen(QColor(col), w))
            painter.drawEllipse(QPointF(x, y), rr, rr)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(Qt.BrushStyle.NoBrush)

    # ---- deep-sky objects ------------------------------------------------------
    def _shape_at(self, kind, aliases, x, y):
        """Is this nebula drawn as a real shape (outline or map region) at (x, y)?"""
        if any(a in self.outlined for a in aliases):
            return True
        look = self.dust_lookup if kind == K_DARK else self.ha_lookup
        if look is None:
            return False
        return look(float(x), float(y)) >= (NEB_DUST_LEVEL if kind == K_DARK else NEB_HA_LEVEL)

    def _select_dsos(self):
        L, d = self.p.layers, self.d
        rows = []
        want = {"Messier": L.get("messier"), "NGC": L.get("ngc"), "IC": L.get("ic"), "Other": L.get("other")}
        # the Caldwell layer only numbers the objects that their own catalog layer shows
        # (NGC 7000 is "NGC 7000 · C20" when NGC is on, and absent when it is off)
        cald = getattr(d, "caldwell", {}) if self.p.labels("caldwell") else {}
        if any(want.values()):
            rows += [r for r in d.dsos if want.get(r[0])]
        for key, cat in (("sharpless", "Sharpless"), ("lbn", "LBN"), ("ldn", "LDN"),
                         ("abell", "Abell"), ("png", "PNG"), ("caldwell", "Caldwell"),
                         ("vdb", "vdB"), ("ced", "Ced")):
            if (cald if key == "caldwell" else L.get(key)):
                rows += d.extra.get(cat, [])
        if not rows:
            return []
        ra = np.array([r[2] for r in rows])
        dec = np.array([r[3] for r in rows])
        x, y, th = self.proj.project(ra, dec)
        keep = np.nonzero(self.inside(x, y) & (th < self.proj.tmax))[0]
        out = []
        rmin = self.p.dso_min / 2.0 * self.p.graphics_scale
        for i in keep:
            layer, label, ra_i, dec_i, mag, maj, mnr, pa, kind, common, _al = rows[i]
            a_mm = (maj / 120.0 * self.mm_per_deg) if maj == maj else 0.0      # semi-major, mm
            cn = next((cald[a] for a in _al if a in cald), 0) if cald else 0
            star = layer == "Messier" or cn             # always on the chart, like Messier
            if mag == mag:
                # a nebula whose real shape is on the chart keeps its label whatever its
                # catalog magnitude (IC 443 on wide fields)
                if mag > self.dso_mag and not star and not (
                        kind in (K_NEB, K_CLNEB, K_RFN, K_DARK) and self._shape_at(kind, _al, x[i], y[i])):
                    continue
            elif (not star and a_mm < 0.9 * rmin and not common
                  and not any(a in self.outlined for a in _al)):
                continue
            has_outline = any(a in self.outlined for a in _al)
            out.append(dict(layer=layer, label=label, ra=ra_i, dec=dec_i, x=float(x[i]), y=float(y[i]),
                            mag=mag, maj=maj, mnr=mnr, pa=pa, kind=kind, a=a_mm, outlined=has_outline,
                            common=common, cald=cn))
        # one object per Caldwell number: the best-known designation keeps it (NGC 7000
        # is C20; Sh2-117, the same nebula listed apart, is not)
        best = {}
        for o in out:
            if o["cald"]:
                k = (self._LAYER_PRIO.get(o["layer"], 9), -o["a"])
                if o["cald"] not in best or k < best[o["cald"]][0]:
                    best[o["cald"]] = (k, id(o))
        for o in out:
            if o["cald"] and best[o["cald"]][1] != id(o):
                o["cald"] = 0
        for o in out:
            if o["layer"] == "Sharpless":
                o["label"] = re.sub(r"^SH2[-\s]*", "Sh2-", o["label"], flags=re.I)
            elif o["layer"] in ("LBN", "LDN"):
                o["label"] = re.sub(r"^(LBN|LDN)\s*", r"\1 ", o["label"])
            elif o["layer"] == "Other":
                # OpenNGC's own Caldwell entries ("C 14", the Double Cluster), written as
                # Caldwell numbers are elsewhere ("C14")
                o["label"] = re.sub(r"^C\s+0*(\d+)$", r"C\1", o["label"])
        if self.p.remove_duplicates:
            out = self._dedupe_dsos(out)
        # Nebulae are drawn as shapes by the nebula layers, never as boxes:
        #  - none of a type whose layer (Emission / Reflection / Dark Nebulae) is off;
        #  - with a real outline (Nebula Outlines layer): label only;
        #  - emission / dark nebulae resolved by the H-alpha / dust maps: label only;
        #  - nebulae too small for the maps (< ~2 map pixels): ellipse at true size;
        #  - reflection nebulae without an outline: ellipse at true size;
        #  - otherwise (the map shows nothing there): not shown.
        Le = self.L
        pix_mm = 6.87 / 60.0 * self.mm_per_deg
        for o in out:
            o["mapped"] = False
            o["hide"] = False
            k = o["kind"]
            tl = self._TYPE_LAYER.get(k)
            if self.p.overlay and tl:
                o["mapped"] = True                       # the photograph shows it: label only
                continue
            if tl and not Le.get(tl):
                o["hide"] = True                         # its nebula type is off
                continue
            if o["outlined"]:
                continue
            if k in (K_NEB, K_CLNEB, K_DARK):
                is_dark = k == K_DARK
                look = self.dust_lookup if is_dark else self.ha_lookup
                if look is None:
                    o["hide"] = True                     # no map shapes on this chart
                    continue
                visible = look(o["x"], o["y"]) >= (NEB_DUST_LEVEL if is_dark else NEB_HA_LEVEL)
                small = 2.0 * o["a"] < 2.0 * pix_mm
                if visible:
                    o["mapped"] = True
                elif small and o["layer"] in ("Messier", "NGC", "IC", "Other"):
                    pass                                 # compact: ellipse symbol
                elif o["cald"]:
                    pass                                 # a Caldwell object stays on the chart
                else:
                    o["hide"] = True
        out = [o for o in out if not o["hide"]]
        for o in out:
            # Lynds / Sharpless entries crowd wide fields: label only those that are
            # not tiny on the chart
            if o["mapped"] and o["layer"] in ("LBN", "LDN", "Sharpless", "Ced"):
                if 2.0 * o["a"] < (1.5 if o["layer"] == "Sharpless" else 4.0):
                    o["skip_label"] = True
        out = [o for o in out if not o.get("skip_label")]
        # Messier (and Caldwell) first, then brighter / larger
        out.sort(key=lambda o: (0 if o["layer"] == "Messier" or o["cald"] else 1,
                                o["mag"] if o["mag"] == o["mag"] else 99.0, -o["a"]))
        if len(out) > 2500:
            self.log(f"DSO layer limited to 2500 of {len(out)} objects.")
            out = out[:2500]
        # on-chart geometry
        for o in out:
            a = max(o["a"], rmin)
            ratio = (o["mnr"] / o["maj"]) if (o["maj"] == o["maj"] and o["maj"] > 0 and o["mnr"] == o["mnr"]) else 1.0
            ratio = float(np.clip(ratio, 0.12, 1.0))
            ang = 0.0
            if o["kind"] in (K_GALAXY, K_NEB, K_RFN, K_DARK, K_CLNEB) and o["pa"] == o["pa"] and ratio < 0.98:
                r1, d1 = sky_offset(o["ra"], o["dec"], o["pa"], 0.02)
                px, py, _ = self.proj.project(r1, d1)
                ang = math.degrees(math.atan2(float(py) - o["y"], float(px) - o["x"]))
                b = max(a * ratio, min(rmin * 0.55, a))
            elif o["kind"] in (K_GALAXY,):
                a = max(a * math.sqrt(ratio), rmin)
                b = max(a * 0.999, rmin * 0.55) if ratio > 0.98 else a
                a, b = a, b
            elif o["kind"] in (K_NEB, K_RFN, K_DARK, K_CLNEB):
                b = max(a * ratio, min(rmin, a))
            else:
                b = a
            o["sa"], o["sb"], o["ang"] = a, b, ang
        # A mapped nebula takes its shape from the map, unless the map region around it
        # is larger than the object, so the map's edge is not its edge: NGC 6334 in the
        # Scorpius HII complex, where the whole chart is above the contour and the
        # object showed as a bare label. Then its catalog ellipse is drawn as well.
        # Only where the map stays above its level all along the visible part of the
        # ellipse, and only at true size (never a minimum-size marker).
        fx0, fy0, fx1, fy1 = self.frame
        t = np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)
        for o in out:
            if (not o["mapped"] or o["layer"] not in ("Messier", "NGC", "IC", "Other")
                    or o["a"] < rmin):
                continue
            is_dark = o["kind"] == K_DARK
            look = self.dust_lookup if is_dark else self.ha_lookup
            if look is None:
                continue
            level = NEB_DUST_LEVEL if is_dark else NEB_HA_LEVEL
            c, sn = math.cos(math.radians(o["ang"])), math.sin(math.radians(o["ang"]))
            ex, ey = o["sa"] * np.cos(t), o["sb"] * np.sin(t)
            px, py = o["x"] + ex * c - ey * sn, o["y"] + ex * sn + ey * c   # as _symbol's QTransform
            vis = (px >= fx0) & (px <= fx1) & (py >= fy0) & (py <= fy1)
            if int(vis.sum()) >= 4 and all(look(float(u), float(v)) >= level
                                           for u, v in zip(px[vis], py[vis])):
                o["map_hides_edge"] = True
        return out

    # the layer that shows each type of nebula
    _TYPE_LAYER = {K_NEB: "halpha", K_CLNEB: "halpha", K_DARK: "dust", K_RFN: "reflection"}

    _LAYER_PRIO = {"Messier": 0, "Caldwell": 0.5, "NGC": 1, "IC": 2, "Other": 3, "Sharpless": 4,
                   "LBN": 5, "vdB": 5.3, "Ced": 5.6, "LDN": 6, "PNG": 7, "Abell": 8}
    _FAMILY = {K_NEB: "n", K_CLNEB: "n", K_RFN: "n", K_DARK: "d", K_PN: "p", K_OC: "c",
               K_GC: "c", K_ASSOC: "c", K_GALAXY: "g", K_GROUP: "g"}

    def _dedupe_dsos(self, objs):
        """The same nebula is listed by several catalogs (NGC 281 = Sh2-184 =
        LBN 616...). Keep the best-known designation and drop the copies."""
        if len(objs) < 2:
            return objs
        objs = sorted(objs, key=lambda o: (self._LAYER_PRIO.get(o["layer"], 9), -o["a"]))
        kept = []
        kx, ky, kr, kf, kl = [], [], [], [], []
        for o in objs:
            fam = self._FAMILY.get(o["kind"], "x")
            if fam == "c" and o["kind"] == K_CLNEB:
                fam = "n"
            if kx:
                dx = np.array(kx) - o["x"]
                dy = np.array(ky) - o["y"]
                dist = np.hypot(dx, dy)
                rr = np.array(kr)
                # same family, other catalog, centres closer than ~40% of the larger size
                tol = np.maximum(np.maximum(0.4 * np.maximum(rr, o["a"]), 4.0 / 60.0 * self.mm_per_deg), 0.6)
                same = (np.array(kf) == fam) & (np.array(kl) != o["layer"]) & (dist < tol)
                if fam == "n":       # an emission region inside a big one of another catalog
                    same |= (np.array(kf) == "n") & (np.array(kl) != o["layer"]) & (dist < 0.5 * rr) & \
                            (o["a"] < rr * 1.2) & (o["a"] > 0.25 * rr)
                if same.any():
                    continue
            kept.append(o)
            kx.append(o["x"]); ky.append(o["y"]); kr.append(max(o["a"], 0.1)); kf.append(fam)
            kl.append(o["layer"])
        return kept

    def _symbol(self, painter, kind, x, y, a, b, ang, gs, clip=True, ghost=False):
        """Draw one DSO symbol with semi-axes a, b (mm) rotated by ang (deg). ghost: a
        dashed, unfilled ellipse only (a catalog size over a nebula the map already fills)."""
        lt, stroke, fill = dso_style(self.p, kind)
        if ghost:
            lt, fill = "Dash", None
        w = 0.20 * gs
        pen = QPen(stroke, w)
        pen.setJoinStyle(Qt.PenJoinStyle.MiterJoin)
        pen_dash(pen, lt, w)
        shape = QPainterPath()
        shape.addEllipse(QPointF(0, 0), a, b)
        tr = QTransform().translate(x, y).rotate(ang)
        shape = tr.map(shape)
        x0, y0, x1, y1 = self.frame
        ext = max(a, b) + w
        clipped = clip and not (x - ext >= x0 and x + ext <= x1 and y - ext >= y0 and y + ext <= y1)
        if clipped:
            fr = QPainterPath()
            fr.addRect(QRectF(x0, y0, x1 - x0, y1 - y0))
            shape = shape.intersected(fr)
        big = max(a, b) > 5.0 and kind in (K_NEB, K_RFN, K_CLNEB)
        if fill is not None:
            fc = QColor(fill)
            if big:                      # large nebulae must not hide the field
                fc.setAlpha(min(fc.alpha(), 40))
            painter.fillPath(shape, QBrush(fc))
        painter.strokePath(shape, pen)
        if clipped or ghost:
            return
        solid = QPen(stroke, w)
        solid.setCapStyle(Qt.PenCapStyle.FlatCap)
        painter.setPen(solid)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        if kind == K_GC:
            painter.drawLine(QPointF(x - a, y), QPointF(x + a, y))
            painter.drawLine(QPointF(x, y - a), QPointF(x, y + a))
        elif kind == K_PN:
            t = max(0.7 * gs, 0.45 * a)
            for ux, uy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                painter.drawLine(QPointF(x + ux * a, y + uy * a), QPointF(x + ux * (a + t), y + uy * (a + t)))
        elif kind == K_CLNEB:
            r = 0.62 * min(a, b)
            if not big:
                painter.setBrush(QBrush(QColor(self.C["map"])))
            painter.drawEllipse(QPointF(x, y), r, r)
            painter.setBrush(Qt.BrushStyle.NoBrush)

    _CAT_LAYER = {"Messier": "messier", "NGC": "ngc", "IC": "ic", "Other": "other",
                  "Sharpless": "sharpless", "LBN": "lbn", "LDN": "ldn", "Abell": "abell", "PNG": "png",
                  "Caldwell": "caldwell", "vdB": "vdb", "Ced": "ced"}

    def _layer_key(self, o):
        """The layer whose marks / labels settings apply to an object: its catalog's."""
        return self._CAT_LAYER.get(o["layer"]) or "ngc"

    def _draw_dsos(self, painter, dsos, gs):
        # large objects first so that small ones remain visible on top
        for o in sorted(dsos, key=lambda o: -o["sa"]):
            if o["outlined"] or (o.get("mapped") and not o.get("map_hides_edge")):
                self.kinds_drawn.add(K_NEB if o["kind"] == K_CLNEB else o["kind"])
                continue                 # its real shape is already on the chart
            if not self.p.marks(self._layer_key(o)):
                continue
            self._symbol(painter, o["kind"], o["x"], o["y"], o["sa"], o["sb"], o["ang"], gs,
                         ghost=bool(o.get("map_hides_edge")))
            self.kinds_drawn.add(o["kind"])

    # ---- labels ---------------------------------------------------------------
    def _bayer_runs(self, i):
        d = self.d
        b = str(d.s_bayer[i])
        if b:
            m = re.match(r"^([A-Za-z]+)[-\s]?(\d*)$", b)
            if m:
                g = GREEK.get(m.group(1).lower())
                if g:
                    return [(g, False)] + ([(m.group(2), True)] if m.group(2) else [])
            return [(b, False)]
        f = str(d.s_flam[i])
        return [(f, False)] if f else None

    def _catalog_designation(self, i):
        """Label for a star without Bayer letter or Flamsteed number (narrow fields):
        its variable-star name ("P Cyg", "V1770 Cyg"), else HD, else HIP."""
        d = self.d
        v = str(d.s_varname[i]) if hasattr(d, "s_varname") else ""
        con = str(d.s_con[i])
        if v and con and v.lower()[:3] not in GREEK:
            return [(f"{v} {con}", False)]
        hd = int(d.s_hd[i]) if hasattr(d, "s_hd") else 0
        if hd > 0:
            return [(f"HD {hd}", False)]
        hip = int(d.s_hip[i])
        return [(f"HIP {hip}", False)] if hip > 0 else None

    # ---- names for the nebula regions -----------------------------------------
    _REGION_FAMILY = {K_NEB: (K_NEB, K_CLNEB), K_DARK: (K_DARK,), K_RFN: (K_RFN, K_NEB)}
    _REGION_PRIO = {"Messier": 0, "Caldwell": 0.5, "NGC": 1, "IC": 2, "Sharpless": 3, "RCW": 3.5,
                    "Other": 4, "vdB": 4.3, "Ced": 4.6, "LBN": 5, "LDN": 6, "DarkNeb": 7}

    def _neb_catalog(self):
        """Every catalogued nebula (all catalogs, whatever layers are on), cached."""
        d = self.d
        cat = getattr(d, "_neb_cat", None)
        if cat is None:
            kinds = (K_NEB, K_CLNEB, K_RFN, K_DARK)
            rows = [r for r in d.dsos if r[8] in kinds]
            for c in ("Caldwell", "Sharpless", "RCW", "vdB", "Ced", "LBN", "LDN", "DarkNeb"):
                rows += [r for r in d.extra.get(c, []) if r[8] in kinds]
            cat = d._neb_cat = (np.array([r[2] for r in rows], dtype=np.float64),
                                np.array([r[3] for r in rows], dtype=np.float64), rows)
        return cat

    @staticmethod
    def _label_of(r):
        """A catalog row's name, written as the object labels write it ("NGC 7000")."""
        layer, label = r[0], str(r[1])
        if layer == "Sharpless":
            return re.sub(r"^SH2[-\s]*", "Sh2-", label, flags=re.I)
        if layer in ("LBN", "LDN"):
            return re.sub(r"^(LBN|LDN)\s*", r"\1 ", label)
        if layer == "NGC" and label[:1].isdigit():
            return f"NGC {label}"
        return label

    def _names_region(self, r):
        """May this catalog row name a nebula shape? Only when its catalog's layer and
        labels are on. RCW and the merged dark-nebula list are no layers: they name
        shapes too, except the Lynds numbers there, which follow the LDN layer."""
        layer = r[0]
        if layer == "RCW":
            return True
        if layer == "DarkNeb":
            return not str(r[1]).startswith("LDN") or self.p.labels("ldn")
        return self.p.labels(self._CAT_LAYER.get(layer) or "ngc")

    def _snap_anchor(self, x, y, kind, a_mm):
        """A nebula's catalog position may fall outside the shape drawn for it (IC 443:
        the outline is its bright rim): point its label at the nearest edge of the shape."""
        best = None
        for k, path in getattr(self, "_neb_regions", []):
            if path.isEmpty() or kind not in self._REGION_FAMILY.get(k, (k,)):
                continue
            if path.contains(QPointF(x, y)):
                return x, y
            for q in path.toSubpathPolygons():
                a = np.array([[pt.x(), pt.y()] for pt in q], dtype=np.float64)
                if len(a) < 3:
                    continue
                dd = np.hypot(a[:, 0] - x, a[:, 1] - y)
                j = int(np.argmin(dd))
                if best is None or dd[j] < best[0]:
                    best = (float(dd[j]), float(a[j, 0]), float(a[j, 1]))
        if best is not None and best[0] <= max(2.0, 1.2 * a_mm):
            return best[1], best[2]
        return x, y

    def _region_labels(self, dsos, todo, fov):
        """Names for the nebula regions drawn on the chart that no label names yet.
        Returns dicts(x, y, label, common, must, n)."""
        regions = [(k, p) for k, p in getattr(self, "_neb_regions", []) if not p.isEmpty()]
        if not regions:
            return []
        P = self.p
        # the smallest region worth a name grows with the field (no clutter on wide charts)
        a_min = 5.0 * max(1.0, fov / 8.0)
        polys = []                         # (kind, ring Nx2, area, path)
        for kind, path in regions:
            rings = []
            for q in path.toSubpathPolygons():
                a = np.array([[pt.x(), pt.y()] for pt in q], dtype=np.float64)
                if len(a) < 3:
                    continue
                sa = 0.5 * float(np.sum(a[:-1, 0] * a[1:, 1] - a[1:, 0] * a[:-1, 1]))
                rings.append((a, sa))
            if not rings:
                continue
            big = max(rings, key=lambda t: abs(t[1]))[1]
            for a, sa in rings:
                if sa * big > 0 and abs(sa) >= a_min:            # outer rings only
                    polys.append((kind, a, abs(sa), path))
        if not polys:
            return []
        polys.sort(key=lambda t: -t[2])

        def dist(a, x, y):
            return float(np.min(np.hypot(a[:, 0] - x, a[:, 1] - y)))

        def near(a, area, path, x, y):
            if path.contains(QPointF(float(x), float(y))):
                bx0, by0 = a.min(axis=0)
                bx1, by1 = a.max(axis=0)
                return bx0 - 0.5 <= x <= bx1 + 0.5 and by0 - 0.5 <= y <= by1 + 0.5
            return dist(a, x, y) <= max(2.0, 0.3 * math.sqrt(area))

        # objects already named on the chart
        named = [(float(o["x"]), float(o["y"]), o["kind"]) for o in dsos
                 if P.labels(self._layer_key(o))]
        ra, dec, rows = self._neb_catalog()
        if not rows:
            return []
        x, y, th = self.proj.project(ra, dec)
        x0, y0, x1, y1 = self.frame
        pad = 15.0
        vis = np.nonzero((th < self.proj.tmax) & (x > x0 - pad) & (x < x1 + pad) &
                         (y > y0 - pad) & (y < y1 + pad))[0]
        allowed = np.zeros(len(rows), dtype=bool)
        allowed[vis] = [self._names_region(rows[i]) for i in vis]
        out, used = [], set()
        for n, (kind, a, area, path) in enumerate(polys[:40]):
            fam = self._REGION_FAMILY.get(kind, (kind,))
            if any(k in fam and near(a, area, path, ox, oy) for ox, oy, k in named):
                continue
            best = None
            for i in vis:
                r = rows[i]
                if r[8] not in fam or id(r) in used or not allowed[i]:
                    continue
                if not near(a, area, path, x[i], y[i]):
                    continue
                maj = r[5] if r[5] == r[5] else 0.0
                prio = self._REGION_PRIO.get(r[0], 9)
                if r[0] == "DarkNeb" and str(r[1]).startswith("B "):
                    prio = 5.5                      # Barnard names before Lynds numbers
                key = (prio, -maj)
                if best is None or key < best[0]:
                    best = (key, i)
            if best is None:
                continue
            i = best[1]
            r = rows[i]
            used.add(id(r))
            px, py = float(x[i]), float(y[i])
            if not (path.contains(QPointF(px, py)) and x0 <= px <= x1 and y0 <= py <= y1):
                k = int(np.argmin(np.hypot(a[:, 0] - px, a[:, 1] - py)))
                px, py = float(a[k, 0]), float(a[k, 1])
            common = popular_name(r[0], str(r[1]), str(r[9] or ""))
            named.append((px, py, r[8]))
            out.append(dict(x=px, y=py, label=self._label_of(r), common=common,
                            must=area >= 4.0 * a_min, n=n))
        return out

    def _draw_labels(self, painter, stars, dsos, ts):
        P, C, d, L = self.p, self.C, self.d, self.p.layers
        pl = self.placer
        # double stars: their bar is part of the symbol, labels keep off it
        bar = np.zeros(len(stars["x"]))
        if P.marks("double") and len(stars["x"]):
            gs = getattr(self, "_gs_last", P.graphics_scale)
            bar = np.where(self._double_flags(stars), stars["r"] + 0.75 * gs, 0.0)
        # obstacles: star discs and DSO symbols
        if not P.overlap_stars:
            for k in np.nonzero((stars["r"] > 0.45) | (bar > 0))[0]:
                x, y, r = float(stars["x"][k]), float(stars["y"][k]), float(stars["r"][k])
                e = max(r, float(bar[k]))
                pl.add((x - e, y - r, x + e, y + r), ("s", int(k)), hard=False)
        for n, o in enumerate(dsos):
            if o["outlined"] or o.get("mapped"):
                continue
            e = min(max(o["sa"], o["sb"]), 6.0)
            pl.add((o["x"] - e, o["y"] - e, o["x"] + e, o["y"] + e), ("d", n), hard=False)
        # every star and symbol, for leader lines (which must not cross any of them)
        mx = [float(v) for v in stars["x"]]
        my = [float(v) for v in stars["y"]]
        mr = [float(v) + 0.12 for v in stars["r"]]
        mo = [("s", k) for k in range(len(stars["x"]))]
        for n, o in enumerate(dsos):
            if o["outlined"] or o.get("mapped"):
                continue
            mx.append(float(o["x"])); my.append(float(o["y"]))
            mr.append(float(min(max(o["sa"], o["sb"]), 6.0)))
            mo.append(("d", n))
        pl.set_marks(mx, my, mr, mo)
        todo = []     # (priority, mag, x, y, rad, text, size, bold, owner, must, alternatives)
        halo = C["halo"]
        # deep-sky labels always name their catalog ("NGC 6888"); star labels follow the
        # field: wide fields keep the short forms ("γ", "34"), narrow ones spell them out
        # ("γ Cyg", "34 Cyg"); narrow fields also add the popular name where there is room
        fov = max(self.fov_w, 1e-6)
        narrow = fov <= 10.0
        with_common = fov <= 6.0
        # deep sky
        s_m, s_n = 2.5 * ts, 2.15 * ts
        for n, o in enumerate(dsos):
            if not P.labels(self._layer_key(o)):
                continue
            mes = o["layer"] == "Messier"
            cn = o.get("cald") if P.labels("caldwell") else 0
            size = s_m if (mes or cn) else s_n
            rad = min(max(o["sa"], o["sb"]) * (0.75 if o["ang"] else 1.0), 5.0)
            if o["outlined"] or o.get("mapped"):
                rad = 0.6
            pr = 0 if mes else (1 if cn else (2 if o["layer"] in ("NGC", "IC", "Other", "Sharpless") else 4))
            # always label Messier and Caldwell objects, and NGC/IC objects that are big on
            # the chart or drawn with their own outline (in rich star fields they may cover stars)
            must = mes or bool(cn) or (o["layer"] in ("NGC", "IC") and
                                       (o["outlined"] or o.get("mapped") or max(o["sa"], o["sb"]) >= 2.0))
            text = str(o["label"])
            # every catalog name keeps its catalog ("NGC 6888", "IC 1396", "Sh2-101")
            if o["layer"] == "NGC" and text[:1].isdigit():
                text = f"NGC {text}"
            elif o["layer"] == "IC" and re.match(r"^I(C)?\s*\d", text):
                text = "IC " + re.sub(r"^I(C)?\s*", "", text)
            alts = [text]
            if cn and o["layer"] != "Caldwell" and text != f"C{cn}":
                # the catalog name always, with the Caldwell number where there is room
                # ("NGC 7000 \u00b7 C20", else "NGC 7000")
                alts = [f"{text} \u00b7 C{cn}", text]
                text = alts[0]
            common = popular_name(o["layer"], str(o["label"]), str(o.get("common") or ""))
            if with_common and common and common.lower() not in text.lower() and \
                    (o["layer"] in ("Messier", "NGC", "IC", "Other", "Ced") or cn):
                alts = [f"{text}  {common}"] + alts
            ax, ay = o["x"], o["y"]
            if (o["outlined"] or o.get("mapped")) and o["kind"] in (K_NEB, K_CLNEB, K_RFN, K_DARK):
                try:
                    ax, ay = self._snap_anchor(float(ax), float(ay), o["kind"], float(o["a"]))
                except Exception:
                    pass
            todo.append((pr, o["mag"] if o["mag"] == o["mag"] else 30.0, ax, ay, rad,
                         text, size, False, ("d", n), must, alts, f"d|{o['layer']}|{o['label']}"))
        # every nebula drawn as a shape gets a name: from the objects on the chart, or
        # from the catalogs whose layer and labels are on (see _names_region)
        try:
            for o in self._region_labels(dsos, todo, fov):
                text = o["label"]
                alts = [text]
                if with_common and o["common"]:
                    alts = [f"{text}  {o['common']}", text]
                todo.append((2, 30.0, o["x"], o["y"], 0.6, text, s_n, False, ("r", o["n"]),
                             o["must"], alts, f"r|{o['label']}"))
        except Exception as e:
            self.log(f"Nebula region labels not placed: {e}")
        # stars
        chosen = set(P.star_names or [])
        if len(stars["x"]) and P.labels("stars"):
            # limits follow the field, not only the star limit chosen by the user, so that
            # a deep star limit on a wide field does not bury the chart in labels
            m_ref = min(self.star_mag, fov_star_mag(fov) + 0.5)
            name_lim = min(m_ref - 4.6, 4.2)
            bay_lim = min(m_ref - 2.4, 6.6)
            flam_lim = min(m_ref - 3.4, 5.6)
            lim = max(bay_lim, name_lim, 99.0 if chosen else -99.0)
            # the main stars of the field are always labelled, whatever their magnitude:
            # their number grows with the map area (a few on a small map, about a dozen on A4)
            x0, y0, x1, y1 = self.frame
            n_main = int(np.clip((x1 - x0) * (y1 - y0) / 100.0 / 40.0, 4, 12))
            hy = np.nonzero((stars["idx"] >= 0) & self.inside(stars["x"], stars["y"], 1.0))[0]
            main = set()
            if len(hy):
                srt = hy[np.argsort(stars["mag"][hy], kind="stable")]
                main = {int(k) for k in srt[:n_main] if stars["mag"][k] <= max(m_ref - 3.0, 4.0)}
            cand = set(np.nonzero(stars["mag"] <= lim)[0].tolist()) | main
            for k in sorted(cand, key=lambda k: -float(stars["mag"][k])):
                hi = int(stars["idx"][k])
                if hi < 0:
                    continue
                mag = float(stars["mag"][k])
                is_main = k in main
                x, y, r = float(stars["x"][k]), float(stars["y"][k]), float(stars["r"][k])
                if bar[k] > 0:                         # beyond the double-star bar
                    r = max(r, float(bar[k]) + 0.4 * ts)
                nm = str(d.s_name[hi])
                if P.labels("starnames") and nm and ((nm in chosen) if chosen else
                                                     (mag <= name_lim or (is_main and narrow))):
                    todo.append((1, mag, x, y, r, nm, 2.35 * ts, False, ("s", int(k)),
                                 mag < 2.0 or is_main, None, f"s|{hi}|name"))
                if P.labels("bayer") and (mag <= max(bay_lim, flam_lim) or is_main):
                    runs = self._bayer_runs(hi)
                    if runs and not ((str(d.s_bayer[hi]) and mag <= bay_lim) or mag <= flam_lim or is_main):
                        runs = None
                    con = str(d.s_con[hi])
                    if runs and narrow and con:
                        runs = list(runs) + [(" " + con, False)]
                    if not runs and narrow and is_main and P.catalog_ids:
                        runs = self._catalog_designation(hi)
                    if runs:
                        todo.append((3, mag, x, y, r, runs, 2.25 * ts, False, ("s", int(k)), is_main, None,
                                     f"s|{hi}|id"))
        edits = P.label_edits or {}
        # labels moved by hand first: they keep their place, the others make room
        todo.sort(key=lambda t: (0 if "dx" in edits.get(t[11], {}) else 1, t[0], t[1]))
        lead_pen = QPen(QColor(P.leader_color), P.leader_width * P.graphics_scale)
        lead_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        hal = halo if P.outlined_labels else None
        lead_halo = QPen(QColor(halo), P.leader_width * P.graphics_scale + 0.22 * ts)
        lead_halo.setCapStyle(Qt.PenCapStyle.FlatCap)
        # outlines in the colour under each label, as for the star halos
        local = (hal is not None and P.halo_map_bg
                 and getattr(self, "_bg_image", None) is not None)
        bg_cache = {}
        for pr, _mag, x, y, rad, text, size, bold, owner, must, alts, key in todo:
            ed = edits.get(key) or {}
            auto_text = text if isinstance(text, str) else "".join(t for t, _sup in text)
            if ed.get("hide"):
                self.label_hidden.append((key, str(ed.get("text") or auto_text)))
                continue
            if ed.get("text"):
                text, alts = str(ed["text"]), None
            placed = None
            if "dx" in ed:
                # where the user put it, whatever it covers
                w, h = self.T.width(text, size, bold), size * 0.74
                lx, ly = x + float(ed["dx"]), y + float(ed["dy"])
                pl.add((lx - 0.2, ly - h - 0.2, lx + w + 0.2, ly + 0.25), None, True)
                placed = ((lx, ly), size, None)
            sizes = (size, size * P.reduction) if 0.2 < P.reduction < 0.999 else (size,)
            alts = alts or [text]
            # the long form (with the popular name) first, where there is room for it
            tries = [(t, sz, False) for t in alts[:-1] for sz in sizes]
            if must:
                tries += [(t, sz, True) for t in alts[:-1] for sz in sizes]
            tries += [(alts[-1], sz, must) for sz in sizes]
            for txt, sz, mu in ([] if placed is not None else tries):
                w = self.T.width(txt, sz, bold)
                h = sz * 0.74
                pos = pl.place(x, y, rad, w, h, owner,
                               must=True if (not P.label_opt and txt is alts[-1]) else mu)
                if pos is not None:
                    placed = (pos, sz, None)
                    break
                if P.leader_lines and txt is alts[-1]:
                    far = pl.place_far(x, y, rad, w, h, owner)
                    if far is not None:
                        placed = (far[:2], sz, far[2:])
                        break
            if placed is None:
                continue
            if "dx" not in ed:
                text = txt
            (lx, ly), sz, lead = placed
            w, h = self.T.width(text, sz, bold), sz * 0.74
            want = ed.get("leader")
            if want is False:
                lead = None
            elif want and lead is None:
                lead = self._leader_to_box(x, y, rad, (lx, ly - h, lx + w, ly))
            self.label_boxes.append(dict(
                key=key, box=(lx, ly - h, lx + w, ly), x=x, y=y, rad=rad, lx=lx, ly=ly,
                text=text if isinstance(text, str) else "".join(t for t, _sup in text),
                auto_text=auto_text, leader=lead is not None, can_lead=True, edited=bool(ed)))
            if lead is not None:
                # from just outside the object to the middle of the label's near side,
                # on a thin halo so that it reads over the Milky Way and the nebulae
                ax, ay, sx, sy = lead
                if hal is not None:
                    if local:
                        lead_halo.setColor(self._halo_color_at(0.5 * (sx + ax), 0.5 * (sy + ay),
                                                               bg_cache))
                    painter.setPen(lead_halo)
                    painter.drawLine(QPointF(sx, sy), QPointF(ax, ay))
                painter.setPen(lead_pen)
                painter.drawLine(QPointF(sx, sy), QPointF(ax, ay))
            if local:
                hal = self._bg_color_box(lx, ly - sz * 0.74, lx + self.T.width(text, sz, bold), ly,
                                         bg_cache)
            self.T.draw(painter, lx, ly, text, sz, C["label"], bold=bold, halo=hal, halo_w=0.55 * ts)

    @staticmethod
    def _leader_to_box(x, y, rad, box, edge=0.15, gap=0.25):
        """Leader line from an object (x, y, radius rad) to the nearest point of a label
        box: (ax, ay, sx, sy), the end on the label and the start on the object, or
        None when the label touches the object."""
        bx0, by0, bx1, by1 = box
        cx, cy = min(max(x, bx0), bx1), min(max(y, by0), by1)
        dx, dy = cx - x, cy - y
        L = math.hypot(dx, dy)
        if L <= rad + edge + gap + 0.3:
            return None
        ux, uy = dx / L, dy / L
        return cx - gap * ux, cy - gap * uy, x + (rad + edge) * ux, y + (rad + edge) * uy

    def _symbol_box(self, painter, kind, cx, cy, r, gs):
        """Legend key for nebulae: a small filled square in the style colours."""
        lt, line, fill = dso_style(self.p, kind)
        pen = QPen(line, 0.18 * gs)
        pen_dash(pen, lt, 0.18 * gs)
        rect = QRectF(cx - r, cy - r, 2 * r, 2 * r)
        if fill is not None:
            painter.fillRect(rect, QBrush(fill))
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(rect)
        if kind == K_CLNEB:
            painter.drawEllipse(QPointF(cx, cy), 0.6 * r, 0.6 * r)

    # ---- legend ---------------------------------------------------------------
    def _draw_legend(self, painter, ts, gs):
        P, C = self.p, self.C
        fam = P.font or QApplication.font().family()
        TT = TextEngine(P.title_font or fam, P.text_as_paths)
        T = TextEngine(P.text_font or fam, P.text_as_paths)
        x0, y0f, x1, y1 = self.frame
        pad = 5.0 * ts if P.layers.get("grid", True) else 0.0
        if P.legend_pos == "Top":
            top = P.margin
        else:
            top = y1 + pad + 1.5 * ts
        painter.setPen(QPen(QColor(C["frame"]), 0.12 * gs))
        ly = top if P.legend_pos != "Top" else top + self.legend_h - 1.5 * ts
        painter.drawLine(QPointF(x0, ly), QPointF(x1, ly))
        if P.legend_pos == "Top":
            top = top - 1.5 * ts
        col = C["text"]
        tsz = P.title_size * 0.3528 * ts           # points -> mm
        s = P.text_size * 0.3528 * ts
        tb, ti = P.title_bold, P.title_italic
        bb, bi = P.text_bold, P.text_italic
        # --- left block: title and chart data
        title = P.title.strip() or self.d.constellation_at(P.ra, P.dec)
        if getattr(self, "page_tag", ""):
            title = f"{title}  ·  {self.page_tag}"          # atlas page
        y = top + 1.5 * ts + tsz
        TT.draw(painter, x0, y, title, tsz, col, bold=tb, italic=ti)
        lines = [
            _tr("Center α {0}  δ {1}").format(fmt_ra(P.ra), fmt_dec(P.dec)),
            _tr("Field {0:.4g}° × {1:.4g}°, 1° = {2:.3g} mm").format(
                self.fov_w, self.fov_h, self.mm_per_deg),
            (_tr("{0} projection, mirrored") if P.mirrored
             else _tr("{0} projection")).format(self.proj.kind),
            _tr("Epoch J2000.0, stars to magnitude {0:.1f}").format(self.star_mag),
        ]
        y += 0.6 * ts
        for ln in lines:
            y += s * 1.48
            T.draw(painter, x0, y, ln, s, col, bold=bb, italic=bi)
        W = x1 - x0
        # --- magnitude scale
        m0 = 0
        m1 = int(math.floor(self.star_mag))
        if m1 - m0 > 10:
            m0 = m1 - 10
        mags = list(range(m0, m1 + 1))
        mx = x0 + W * 0.33
        step = min(5.2 * ts, (W * 0.25) / max(len(mags), 1))
        cy = top + 7.5 * ts
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(QColor(C["star_none"] if P.black_white else "#111111")))
        for k, m in enumerate(mags):
            r = float(self._star_radius(m))
            painter.drawEllipse(QPointF(mx + k * step, cy), r, r)
            T.draw(painter, mx + k * step, cy + 3.0 * ts + s, str(m), s, col, align="c", bold=bb, italic=bi)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        T.draw(painter, mx + (len(mags) - 1) * step / 2.0, cy + 4.6 * ts + 2 * s, _tr("Magnitudes"), s, col,
               align="c", bold=bb, italic=bi)
        # --- symbol key: only what appears on the chart
        kinds = [K_GALAXY, K_GROUP, K_OC, K_GC, K_PN, K_NEB, K_RFN, K_CLNEB, K_DARK, K_ASSOC]
        items = [("dso", k, _kind_label(KIND_NAMES[k])) for k in kinds if k in self.kinds_drawn]
        if self.has_var:
            items.append(("var", None, _tr("Variable star")))
        if self.has_dbl:
            items.append(("dbl", None, _tr("Double star")))
        if not items:
            items = []
        rows = 3
        colw = (max(T.width(n, s) for _a, _b, n in items) + 7.0 * ts) if items else 0.0
        ncol = int(math.ceil(len(items) / rows))
        kx = x1 - ncol * colw
        kx = max(kx, mx + len(mags) * step + 4.0)
        r = 1.15 * ts
        for n, (what, k, name) in enumerate(items):
            cx = kx + (n // rows) * colw + r
            yy = top + 4.4 * ts + (n % rows) * max(3.4 * ts, 1.6 * s)
            if what == "dso":
                b = r * (0.6 if k == K_GALAXY else 1.0)
                if k in (K_NEB, K_RFN, K_DARK, K_CLNEB):
                    self._symbol_box(painter, k, cx, yy, r, gs * min(ts, 1.0))
                else:
                    self._symbol(painter, k, cx, yy, r, b, 0.0, gs * min(ts, 1.0), clip=False)
            else:
                dot = 0.55 * ts
                colr = "#111111"
                if what == "dbl":
                    painter.setPen(QPen(QColor(colr), 0.18 * gs))
                    painter.drawLine(QPointF(cx - r, yy), QPointF(cx + r, yy))
                else:
                    painter.setPen(QPen(QColor(colr), 0.14 * gs))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawEllipse(QPointF(cx, yy), r * 0.95, r * 0.95)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QBrush(QColor(colr)))
                painter.drawEllipse(QPointF(cx, yy), dot, dot)
                painter.setBrush(Qt.BrushStyle.NoBrush)
            T.draw(painter, cx + r + 1.4 * ts, yy + s * 0.36, name, s, col, bold=bb, italic=bi)
        # --- credits
        cs = max(1.5 * ts, 0.83 * s)
        yb = top + self.legend_h - 3.2 * ts
        T.draw(painter, x1, yb - 2.6 * ts, _tr("Seti Astro Suite Pro — sky chart"), cs, col, align="r")
        T.draw(painter, x1, yb, _tr("Data: ESA/Gaia/DPAC, HYG 4.1, OpenNGC, d3-celestial"), cs, col, align="r")


# -----------------------------------------------------------------------------
# Output
# -----------------------------------------------------------------------------
def render_svg(params: ChartParams, data: ChartData, path: str, log=print) -> ChartRenderer:
    from PyQt6.QtSvg import QSvgGenerator
    r = ChartRenderer(params, data, log)
    k = 10.0                               # user units per mm
    gen = QSvgGenerator()
    gen.setFileName(path)
    gen.setSize(QSize(int(round(r.pw * k)), int(round(r.ph * k))))
    gen.setViewBox(QRectF(0, 0, r.pw * k, r.ph * k))
    gen.setResolution(254)
    gen.setTitle(params.title or "Sky chart")
    gen.setDescription("Generated by Seti Astro Suite Pro")
    p = QPainter(gen)
    try:
        p.scale(k, k)
        r.render(p)
    finally:
        p.end()
    return r


def render_pdf(params: ChartParams, data: ChartData, path: str, log=print) -> ChartRenderer:
    r = ChartRenderer(params, data, log)
    w = QPdfWriter(path)
    w.setPageSize(QPageSize(QSizeF(r.pw, r.ph), QPageSize.Unit.Millimeter))
    w.setPageMargins(QMarginsF(0, 0, 0, 0))
    w.setResolution(1200)
    w.setTitle(params.title or "Sky chart")
    w.setCreator("Seti Astro Suite Pro")
    p = QPainter(w)
    try:
        k = 1200.0 / 25.4
        p.scale(k, k)
        r.render(p)
    finally:
        p.end()
    return r


# -----------------------------------------------------------------------------
# Atlas: a region covered by pages of one field, in a multi-page PDF
# -----------------------------------------------------------------------------
ATLAS_REGIONS = ("constellation", "field")


def _unit(ra, dec):
    ra, dec = np.asarray(ra, dtype=np.float64) * D2R, np.asarray(dec, dtype=np.float64) * D2R
    return np.vstack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def _constellation_test(data: ChartData, cid: str):
    """contains(ra, dec) -> bool array for one constellation (all its border rings),
    and its densified border (ra, dec)."""
    parts, bra, bdec = [], [], []
    for ring in data.con_polys.get(cid) or []:
        ring = np.asarray(ring, dtype=np.float64)
        if len(ring) < 3:
            continue
        if np.any(ring[0] != ring[-1]):
            ring = np.vstack([ring, ring[:1]])
        r1, d1 = ChartRenderer._densify(ring, 0.5)
        bra.append(r1)
        bdec.append(d1)
        # the ring in the stereographic plane around its mean direction, where the
        # constellation (smaller than a hemisphere) is the ring's inside
        v = _unit(r1, d1)
        m = v.mean(axis=1)
        m /= np.linalg.norm(m)
        e = np.cross([0.0, 0.0, 1.0], m)
        if np.linalg.norm(e) < 1e-9:
            e = np.array([0.0, 1.0, 0.0])
        e /= np.linalg.norm(e)
        n = np.cross(m, e)
        k = 2.0 / (1.0 + m @ v)
        cos_r = float((m @ v).min())
        parts.append((m, e, n, k * (e @ v), k * (n @ v), cos_r))

    def contains(ra, dec):
        u = _unit(np.atleast_1d(ra), np.atleast_1d(dec))
        out = np.zeros(u.shape[1], dtype=bool)
        for m, e, n, qx, qy, cos_r in parts:
            c = m @ u
            near = np.nonzero(c >= cos_r - 0.01)[0]
            if not len(near):
                continue
            k = 2.0 / np.maximum(1.0 + c[near], 1e-6)
            px, py = k * (e @ u[:, near]), k * (n @ u[:, near])
            out[near] |= ChartRenderer._pip(px, py, qx, qy)
        return out

    if not bra:
        return None, None, []
    return contains, (np.concatenate(bra), np.concatenate(bdec)), list(zip(bra, bdec))


def _atlas_base(params: ChartParams) -> ChartParams:
    """The chart settings every atlas page shares: north up, no image outline."""
    return replace(params, rotation=0.0, mirrored=False, outline=[], outline_name="", image_mag=0.0,
                   match_image=False, ref_grid={}, overlay=False)


def _page_box(r: "ChartRenderer", n=9):
    """Sky positions of an n x n grid over a page's map frame."""
    x0, y0, x1, y1 = r.frame
    gx, gy = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, n))
    return r.proj.inverse(gx.ravel(), gy.ravel())


def _in_page(r: "ChartRenderer", ra, dec, pad=0.0):
    x, y, th = r.proj.project(np.atleast_1d(np.asarray(ra, dtype=np.float64)),
                              np.atleast_1d(np.asarray(dec, dtype=np.float64)))
    return (th < r.proj.tmax) & np.isfinite(x) & r.inside(x, y, pad)


def atlas_layout(params: ChartParams, data: ChartData, region: str = "constellation",
                 page_fov: float = 15.0, overlap: float = 0.10, log=print):
    """Pages that cover a region of the sky with charts of one field.

    region: 'constellation' (the constellation at the chart centre, or the one the
    title names) or 'field' (the area of the chart as set up). The pages are north
    up, in declination bands from north to south; a band's step in right ascension
    follows its declination, a region with a celestial pole in it gets a polar
    page, and pages that do not reach the region are left out. The overlap grows
    until every point of the region is on a page.

    Returns (overview ChartParams, [page ChartParams], region name, the region's
    border rings as [(ra, dec)] for a constellation)."""
    base = _atlas_base(params)
    page_fov = float(min(max(page_fov, 0.5), 90.0))
    probe = ChartRenderer(replace(base, ra=0.0, dec=0.0, fov=page_fov), data, log)
    fw, fh = probe.fov_w, probe.fov_h
    x0, y0, x1, y1 = probe.frame
    aspect = (x1 - x0) / max(y1 - y0, 1e-6)
    if region == "constellation":
        cid = data._constellation_id(params.title) if params.title.strip() else None
        cid = cid or data._constellation_id(data.constellation_at(params.ra, params.dec))
        contains, border, rings = _constellation_test(data, cid) if cid else (None, None, [])
        if contains is None:
            raise ValueError("No constellation found for the atlas.")
        name = next((nm for k, (nm, _a, _b, _r) in data.con_names.items() if k[:3] == cid), cid)
        v = data.constellation_view(cid, aspect, params.projection)
        over = replace(base, ra=v[0], dec=v[1], fov=v[2], title=params.title or name)
        bra, bdec = border
    else:
        if region != "field":
            raise ValueError(f"Unknown atlas region: {region}")
        rings = []
        over = replace(base, title=params.title)
        ro = ChartRenderer(over, data, log)
        name = params.title.strip() or data.constellation_at(params.ra, params.dec)

        def contains(ra, dec, _r=ro):
            return _in_page(_r, ra, dec)

        bra, bdec = _page_box(ro, 41)
        bra, bdec = bra[np.isfinite(bra)], bdec[np.isfinite(bdec)]
    pole_n, pole_s = bool(contains(0.0, 90.0)[0]), bool(contains(0.0, -90.0)[0])
    dec_lo = -90.0 if pole_s else float(np.min(bdec))
    dec_hi = 90.0 if pole_n else float(np.max(bdec))
    c = _unit(bra, bdec).mean(axis=1)
    ra_c = math.degrees(math.atan2(c[1], c[0])) % 360.0
    dra = (bra - ra_c + 180.0) % 360.0 - 180.0
    ra_lo, ra_hi = ra_c + float(dra.min()), ra_c + float(dra.max())
    full = pole_n or pole_s or ra_hi - ra_lo > 300.0
    # points of the region, to check the coverage
    sp = max(fh / 6.0, 0.25)
    gd = np.arange(dec_lo, dec_hi + sp, sp)
    pts_ra, pts_dec = [], []
    for d in np.clip(gd, -89.9, 89.9):
        s = sp / max(math.cos(d * D2R), 0.02)
        rr = np.arange(0.0, 360.0, s) if full else np.arange(ra_lo, ra_hi + s, s)
        pts_ra.append(rr % 360.0)
        pts_dec.append(np.full(len(rr), d))
    pts_ra, pts_dec = np.concatenate(pts_ra), np.concatenate(pts_dec)
    keep = contains(pts_ra, pts_dec)
    pts_ra = np.concatenate([pts_ra[keep], bra[::4] % 360.0])
    pts_dec = np.concatenate([pts_dec[keep], bdec[::4]])

    def tile(ov):
        centres = []
        # a page's straight top and bottom edges cut the curved parallels at the
        # corners: the outer bands reach a little beyond the region
        lo, hi = dec_lo - 0.5 * ov * fh, dec_hi + 0.5 * ov * fh
        if pole_n:
            centres.append((0.0, 90.0))
            hi = 90.0 - fh / 2.0 + ov * fh
        if pole_s:
            lo = -90.0 + fh / 2.0 - ov * fh
        step_d = fh * (1.0 - ov)
        span = hi - lo
        nb = 1 if span <= fh else int(math.ceil((span - fh) / step_d)) + 1
        bands = [(lo + hi) / 2.0] if nb == 1 else list(np.linspace(hi - fh / 2.0, lo + fh / 2.0, nb))
        for dc in bands:
            a, b = dc - fh / 2.0, dc + fh / 2.0
            d_eq = 0.0 if a < 0.0 < b else min(abs(a), abs(b))
            cosd = max(math.cos(min(d_eq, 89.0) * D2R), 0.02)
            cover = fw / cosd
            step = cover * (1.0 - ov)
            if full:
                n = max(1, int(math.ceil(360.0 / step)))
                ras = [(360.0 / n) * (i + 0.5) for i in range(n)]
            else:
                w = ra_hi - ra_lo + ov * cover
                n = 1 if w <= cover else int(math.ceil((w - cover) / step)) + 1
                mid = (ra_lo + ra_hi) / 2.0
                ras = [mid + (i - (n - 1) / 2.0) * step for i in range(n)]
            for r_ in sorted(ras, reverse=True):          # east is left: right ascension falls
                centres.append((r_ % 360.0, float(np.clip(dc, -89.999, 89.999))))
        if pole_s:
            centres.append((0.0, -90.0))
        rs = []
        for ra0, dec0 in centres:
            pr = ChartRenderer(replace(base, ra=ra0, dec=dec0, fov=page_fov), data, log)
            gra, gdec = _page_box(pr)
            ok = np.isfinite(gra)
            if contains(gra[ok], gdec[ok]).any() or _in_page(pr, pts_ra, pts_dec).any():
                rs.append(pr)
        if not len(pts_ra):
            return rs, 1.0
        M = np.array([_in_page(pr, pts_ra, pts_dec) for pr in rs], dtype=bool).reshape(len(rs), -1)
        # drop the pages whose part of the region the others already show (near the
        # poles the bands overlap a lot), the least useful first
        alive = np.ones(len(rs), dtype=bool)
        while True:
            cnt = M[alive].sum(axis=0)
            best = None
            for i in np.nonzero(alive)[0]:
                mine = M[i]
                if not mine.any() or np.all(cnt[mine] >= 2):
                    u = int(mine.sum())
                    if best is None or u < best[0]:
                        best = (u, i)
            if best is None:
                break
            alive[best[1]] = False
        rs = [r for r, a in zip(rs, alive) if a]
        covered = M[alive].any(axis=0) if alive.any() else np.zeros(M.shape[1], dtype=bool)
        return rs, float(np.mean(covered))

    ov = min(max(float(overlap), 0.0), 0.5)
    pages, cov = tile(ov)
    while cov < 1.0 and ov < 0.5:
        ov = min(ov + 0.05, 0.5)
        pages, cov = tile(ov)
    if cov < 1.0:
        log(f"Atlas: {100.0 * (1.0 - cov):.1f}% of the region is not on any page.")
    elif ov > overlap + 1e-6:
        log(f"Atlas: overlap raised to {100.0 * ov:.0f}% to cover the whole region.")
    # the overview takes in every page
    if pages:
        ro = ChartRenderer(over, data, log)
        cx, cy = (ro.frame[0] + ro.frame[2]) / 2.0, (ro.frame[1] + ro.frame[3]) / 2.0
        hw, hh = (ro.frame[2] - ro.frame[0]) / 2.0, (ro.frame[3] - ro.frame[1]) / 2.0
        f = 1.0
        for pr in pages:
            gra, gdec = _page_box(pr, 5)
            x, y, th = ro.proj.project(gra, gdec)
            ok = np.isfinite(x) & (th < ro.proj.tmax)
            if ok.any():
                f = max(f, float(np.max(np.abs(x[ok] - cx))) / hw, float(np.max(np.abs(y[ok] - cy))) / hh)
        if f > 1.0:
            over = replace(over, fov=min(over.fov * f * 1.04, _PROJ_FOVMAX.get(over.projection, 240.0)))
    return over, [pr.p for pr in pages], name, rings


def _atlas_neighbours(rs):
    """{page index: {side: number of the page beyond that side}}."""
    out = {}
    for i, r in enumerate(rs):
        x0, y0, x1, y1 = r.frame
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        sides = {"top": (cx, y0 - 3.0), "bottom": (cx, y1 + 3.0), "left": (x0 - 3.0, cy),
                 "right": (x1 + 3.0, cy)}
        refs = {}
        for side, (sx, sy) in sides.items():
            ra, dec = r.proj.inverse(np.array([sx]), np.array([sy]))
            if not np.isfinite(ra[0]):
                continue
            best = None
            for j, q in enumerate(rs):
                if j == i or not _in_page(q, ra, dec, pad=1.0)[0]:
                    continue
                x, y, _t = q.proj.project(ra, dec)
                qx, qy = (q.frame[0] + q.frame[2]) / 2.0, (q.frame[1] + q.frame[3]) / 2.0
                dd = float(np.hypot(x[0] - qx, y[0] - qy))
                if best is None or dd < best[0]:
                    best = (dd, j)
            if best is not None:
                refs[side] = str(best[1] + 1)
        out[i] = refs
    return out


def _draw_atlas_index(painter, ro: "ChartRenderer", rs, outline=None):
    """Outline and number every page on the overview chart, over the region's outline."""
    x0, y0, x1, y1 = ro.frame
    painter.save()
    painter.setClipRect(QRectF(x0, y0, x1 - x0, y1 - y0))
    col = QColor("#000000" if ro.p.black_white else "#b03a2e")
    pen = QPen(col, 0.30 * ro.p.graphics_scale)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    ts = ro.p.text_scale
    T = getattr(ro, "T", None) or TextEngine(ro.p.font or QApplication.font().family(), ro.p.text_as_paths)
    if outline:
        hl = QColor(col)
        hl.setAlpha(110)
        for ra, dec in outline:
            ro._stroke_sky(painter, np.asarray(ra), np.asarray(dec), hl, 0.9 * ro.p.graphics_scale)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
    for k, pr in enumerate(rs):
        a0, b0, a1, b1 = pr.frame
        t = np.linspace(0.0, 1.0, 40)
        ex = np.concatenate([a0 + (a1 - a0) * t, np.full(40, a1), a1 - (a1 - a0) * t, np.full(40, a0)])
        ey = np.concatenate([np.full(40, b0), b0 + (b1 - b0) * t, np.full(40, b1), b1 - (b1 - b0) * t])
        ra, dec = pr.proj.inverse(ex, ey)
        x, y, th = ro.proj.project(ra, dec)
        ok = np.isfinite(x) & (th < ro.proj.tmax)
        path = QPainterPath()
        pen_down = False
        for u, v, g in zip(x.tolist(), y.tolist(), ok.tolist()):
            if not g:
                pen_down = False
                continue
            if pen_down:
                path.lineTo(u, v)
            else:
                path.moveTo(u, v)
                pen_down = True
        painter.drawPath(path)
        cx, cy, cth = ro.proj.project(np.array([pr.p.ra]), np.array([pr.p.dec]))
        if np.isfinite(cx[0]) and cth[0] < ro.proj.tmax:
            T.draw(painter, float(cx[0]), float(cy[0]) + 1.6 * ts, str(k + 1), 4.5 * ts, col, bold=True,
                   halo=ro.C["map"], halo_w=0.9 * ts, align="c")
    painter.restore()


def render_atlas_pdf(params: ChartParams, data: ChartData, path: str, region: str = "constellation",
                     page_fov: float = 15.0, overlap: float = 0.10, log=print, progress=None) -> int:
    """A multi-page PDF: an index chart of the region with the pages outlined and
    numbered, then one chart per page, each telling which page continues it beyond
    every side. progress(done, total) may return False to stop. Returns the page count."""
    over, pages, name, outline = atlas_layout(params, data, region, page_fov, overlap, log)
    if not pages:
        raise ValueError("The atlas has no page.")
    rs = [ChartRenderer(p, data, log) for p in pages]
    refs = _atlas_neighbours(rs)
    n = len(rs)
    ro = ChartRenderer(over, data, log)
    ro.page_tag = _tr("Atlas index, {0} pages").format(n)
    w = QPdfWriter(path)
    w.setPageSize(QPageSize(QSizeF(ro.pw, ro.ph), QPageSize.Unit.Millimeter))
    w.setPageMargins(QMarginsF(0, 0, 0, 0))
    w.setResolution(1200)
    w.setTitle(_tr("Atlas of {0}").format(params.title or name))
    w.setCreator("Seti Astro Suite Pro")
    p = QPainter(w)
    try:
        k = 1200.0 / 25.4
        p.scale(k, k)
        ro.render(p)
        _draw_atlas_index(p, ro, rs, outline)
        done = 0
        for i, r in enumerate(rs):
            if progress is not None and progress(i, n) is False:
                log("Atlas stopped.")
                break
            w.newPage()
            r.page_tag = f"{i + 1} / {n}"
            r.atlas_refs = refs.get(i, {})
            r.render(p)
            done += 1
        if progress is not None and done == n:
            progress(n, n)
    finally:
        p.end()
    return done


def render_image(params: ChartParams, data: ChartData, dpi: float = 300.0, log=print):
    """-> (QImage, renderer)"""
    r = ChartRenderer(params, data, log)
    k = dpi / 25.4
    W, H = int(round(r.pw * k)), int(round(r.ph * k))
    if W * H > 400e6:
        raise ValueError("The image would be too large; lower the resolution.")
    img = QImage(W, H, QImage.Format.Format_RGB32)
    img.fill(QColor("#ffffff"))
    p = QPainter(img)
    try:
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        p.scale(k, k)
        r.render(p)
    finally:
        p.end()
    return img, r


# Layers that make sense over a survey photograph. The photograph already shows
# the Milky Way, the nebulae and the stars themselves, so those are labelled,
# never painted; the grid is the host chart's own.
OVERLAY_LAYERS = ("ecliptic", "galactic", "borders", "lines", "connames", "messier", "ngc", "ic",
                  "other", "sharpless", "lbn", "ldn", "abell", "png", "caldwell", "vdb", "ced",
                  "starnames", "bayer",
                  "variable", "double")
OVERLAY_DEFAULTS = {"borders": True, "lines": True, "connames": True, "messier": True,
                    "ngc": True, "ic": True, "starnames": True, "bayer": True}


def overlay_params(layers: dict, *, text_scale: float = 1.0,
                   graphics_scale: float = 1.0) -> ChartParams:
    """ChartParams for an overlay, from {layer key: on} (keys in OVERLAY_LAYERS)."""
    lay = {k: False for k, _n, _d, _on in LAYERS}
    for k in OVERLAY_LAYERS:
        lay[k] = bool(layers.get(k, OVERLAY_DEFAULTS.get(k, False)))
    # star names and Bayer letters are labels of the bright-star layer, whose
    # discs stay off: the photograph has the stars
    lay["stars"] = bool(lay["starnames"] or lay["bayer"] or lay["variable"] or lay["double"])
    return ChartParams(
        layers=lay, layer_marks={"stars": False, "gaia": False}, overlay=True, legend=False,
        dso_styles=dict(OVERLAY_DSO_STYLES), black_white=False, text_scale=float(text_scale),
        graphics_scale=float(graphics_scale), online_colors=False, halo_map_bg=False,
        halo_color="#000000")


def render_overlay(params: ChartParams, data: "ChartData", wcs, w: int, h: int,
                   px_per_mm: float | None = None, log=print) -> np.ndarray:
    """
    The chart's labels and linework drawn on a w x h image whose celestial WCS
    is `wcs`, as float32 RGBA in [0, 1], rows in FITS order (row 0 = pixel y 0,
    the bottom row), ready for imshow(..., origin="lower") over that image.

    It reuses the reference-grid path (ref_grid_geometry), which reproduces an
    image's pixel grid exactly. That path counts rows top-down, so the WCS is
    handed over with its second pixel axis reversed, and the result is flipped
    back. SIP terms are not carried: a survey cutout has none.
    """
    M = np.asarray(wcs.pixel_scale_matrix, dtype=np.float64).copy()   # deg/px, FITS rows
    cr = wcs.wcs.crpix
    c0x, c0y = float(cr[0]) - 1.0, float(cr[1]) - 1.0
    M[:, 1] *= -1.0                                   # y' = (h - 1) - y
    code = ""
    try:
        toks = [t for t in str(wcs.wcs.ctype[0]).split("-") if t]
        code = toks[1].upper() if len(toks) > 1 else ""
    except Exception:
        pass
    ref = {"w": int(w), "h": int(h),
           "crval": [float(wcs.wcs.crval[0]), float(wcs.wcs.crval[1])],
           "crpix0": [c0x, (h - 1.0) - c0y], "cd": M.tolist(),
           "proj": _PROJ_OF_FITS.get(code, "Gnomonic")}
    # Symbol and text sizes are in millimetres; pick the scale a ~22 cm wide
    # chart would have, so labels read the same at any output size.
    k = float(px_per_mm) if px_per_mm else max(w, h) / 220.0
    P = replace(params, match_image=True, ref_grid=ref, resolution=k * 25.4,
                res_unit="pixels per inch", overlay=True, legend=False, outline=[])
    r = ChartRenderer(P, data, log)
    img = QImage(int(w), int(h), QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(QColor(0, 0, 0, 0))
    p = QPainter(img)
    try:
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        p.scale(k, k)
        r.render(p)
    finally:
        p.end()
    im = img.convertToFormat(QImage.Format.Format_RGBA8888)
    bpl = im.bytesPerLine()
    ptr = im.constBits()
    ptr.setsize(int(h) * bpl)
    a = np.frombuffer(ptr, dtype=np.uint8).reshape(int(h), bpl)[:, : int(w) * 4].reshape(int(h), int(w), 4)
    return np.ascontiguousarray(a[::-1].astype(np.float32) / 255.0)


class WcsProjection:
    """
    Drop-in for Projection, backed by an image's own astropy WCS -- distortion
    (SIP / lookup tables) included -- so chart layers land exactly where the
    image's stars are. Projection's ref-grid path keeps only the linear part of a
    WCS, which on a wide-field or lens solution puts labels pixels to tens of
    pixels off their objects toward the corners.

    Chart millimetres are image pixels times `mm_per_px`: pixel (x, y), 0-based,
    rows top-down as SASpro stores images, sits at (x * mm_per_px, y * mm_per_px)
    -- the same x * s mapping the view's RA/Dec grid uses, so the two agree.

    Sky -> pixel goes through the linear WCS for everything, and through the full
    (iterative) inverse only for points near the image: a distortion polynomial
    inverted far outside the frame does not converge, and those points only
    matter for clipping lines that leave the picture anyway.
    """

    kind = "WCS"

    def __init__(self, wcs, w_px: int, h_px: int, mm_per_px: float, tmax_deg: float = 80.0):
        self.w = wcs
        self.W, self.H = int(w_px), int(h_px)
        self.f = float(mm_per_px)
        self.page_w, self.page_h = self.W * self.f, self.H * self.f
        self.tmax = tmax_deg * D2R
        self.rot, self.mir = 0.0, False
        self._dist = bool(getattr(wcs, "has_distortion", False))
        cx, cy = (self.W - 1) / 2.0, (self.H - 1) / 2.0
        ra0, dec0 = wcs.all_pix2world(np.array([cx]), np.array([cy]), 0)
        self.ra0, self.dec0 = float(ra0[0]) * D2R, float(dec0[0]) * D2R
        self.cx, self.cy = cx * self.f, cy * self.f
        try:
            from astropy.wcs.utils import proj_plane_pixel_scales
            deg_px = float(np.mean(np.abs(proj_plane_pixel_scales(wcs.celestial if hasattr(wcs, "celestial") else wcs))))
        except Exception:
            deg_px = 1.0 / 3600.0
        self.deg_px = deg_px
        self.mm_per_deg = self.f / max(deg_px, 1e-12)
        self.scale = self.mm_per_deg / D2R           # mm per radian, near the centre
        self.fov_w, self.fov_h = self.W * deg_px, self.H * deg_px

    def fit(self, *_a, **_k):
        pass                                         # the WCS is the geometry

    def R(self, t):
        return np.asarray(t, dtype=np.float64)

    def Rinv(self, r):
        return np.asarray(r, dtype=np.float64)

    def _theta(self, a, d):
        s0, c0 = math.sin(self.dec0), math.cos(self.dec0)
        cost = s0 * np.sin(d) + c0 * np.cos(d) * np.cos(a - self.ra0)
        return np.arccos(np.clip(cost, -1.0, 1.0))

    def project(self, ra_deg, dec_deg):
        """-> x_mm, y_mm, theta(rad); NaN (and theta beyond tmax) where it fails."""
        ra = np.atleast_1d(np.asarray(ra_deg, dtype=np.float64))
        dec = np.atleast_1d(np.asarray(dec_deg, dtype=np.float64))
        theta = self._theta(ra * D2R, dec * D2R)
        px = np.full(ra.shape, np.nan)
        py = np.full(ra.shape, np.nan)
        ok = np.isfinite(ra) & np.isfinite(dec) & (theta < self.tmax)
        if ok.any():
            try:
                lx, ly = self.w.wcs_world2pix(ra[ok], dec[ok], 0)
                px[ok], py[ok] = lx, ly
            except Exception:
                pass
            if self._dist:
                m = self.W * 0.3, self.H * 0.3
                near = ok & np.isfinite(px) & (px > -m[0]) & (px < self.W + m[0]) & \
                    (py > -m[1]) & (py < self.H + m[1])
                if near.any():
                    try:
                        fx, fy = self.w.all_world2pix(ra[near], dec[near], 0, quiet=True,
                                                      maxiter=30, tolerance=1e-4)
                        good = np.isfinite(fx) & np.isfinite(fy)
                        idx = np.nonzero(near)[0]
                        px[idx[good]], py[idx[good]] = fx[good], fy[good]
                    except Exception:
                        pass
        bad = ~(np.isfinite(px) & np.isfinite(py))
        theta = np.where(bad, self.tmax + 1.0, theta)
        x, y = px * self.f, py * self.f
        if np.ndim(ra_deg) == 0:
            return x[0], y[0], theta[0]
        return x, y, theta

    def inverse(self, x_mm, y_mm):
        """-> ra_deg, dec_deg (NaN where the WCS cannot answer)"""
        x = np.atleast_1d(np.asarray(x_mm, dtype=np.float64)) / self.f
        y = np.atleast_1d(np.asarray(y_mm, dtype=np.float64)) / self.f
        try:
            ra, dec = self.w.all_pix2world(x, y, 0)
            ra = np.mod(np.asarray(ra, dtype=np.float64), 360.0)
            dec = np.asarray(dec, dtype=np.float64)
        except Exception:
            ra = np.full(x.shape, np.nan)
            dec = np.full(x.shape, np.nan)
        return ra, dec


# Layers the image-view overlay offers (the RA/Dec grid is the view's own).
WCS_OVERLAY_GROUPS = {
    "constellations": ("borders", "lines", "connames"),
    "dso": ("messier", "ngc", "ic", "other", "sharpless", "lbn", "ldn", "abell", "png", "caldwell",
            "vdb", "ced"),
    "stars": ("starnames", "bayer"),
}


# Image views' own layer choice (Settings > WCS + Chart Overlay > Layers…),
# kept apart from Finder Chart's. Until it is saved, the three switches it
# replaced seed it (each turning its whole group above on or off), so what a
# view draws doesn't change until the layers are actually picked.
WCS_OVERLAY_LAYERS_KEY = "wcs_chart/layers"
WCS_OVERLAY_DEFAULTS = {k: (k in {m for g in WCS_OVERLAY_GROUPS.values() for m in g})
                        for k in OVERLAY_LAYERS}
WCS_OVERLAY_OPTION_DEFAULTS = {"dso_mag": 0.0, "text_scale": 1.6, "graphics_scale": 1.3}
_WCS_OVERLAY_LEGACY = {"constellations": "wcs_chart/constellations", "dso": "wcs_chart/dso",
                       "stars": "wcs_chart/star_names"}
_WCS_OVERLAY_GROUP_NAMES = {"constellations": QT_TRANSLATE_NOOP("SkychartEngine", "Constellations"),
                            "dso": QT_TRANSLATE_NOOP("SkychartEngine", "all deep-sky catalogs"),
                            "stars": QT_TRANSLATE_NOOP("SkychartEngine", "star labels")}


def wcs_overlay_config(settings) -> dict:
    """The image views' chart overlay: {"layers": {key: on} for every
    OVERLAY_LAYERS key, "dso_mag" (0 = automatic), "text_scale",
    "graphics_scale"}."""
    import json as _json
    lay = None
    raw = settings.value(WCS_OVERLAY_LAYERS_KEY, "", type=str) or ""
    if raw:
        try:
            d = _json.loads(raw)
            if isinstance(d, dict):
                lay = {k: bool(d.get(k, False)) for k in OVERLAY_LAYERS}
        except Exception:
            lay = None
    if lay is None:
        lay = {k: False for k in OVERLAY_LAYERS}
        for g, key in _WCS_OVERLAY_LEGACY.items():
            on = bool(settings.value(key, True, type=bool))
            for k in WCS_OVERLAY_GROUPS[g]:
                lay[k] = on
    out = {"layers": lay}
    for k, d in WCS_OVERLAY_OPTION_DEFAULTS.items():
        try:
            out[k] = float(settings.value(f"wcs_chart/{k}", d, type=float))
        except Exception:
            out[k] = float(d)
    return out


def save_wcs_overlay_config(settings, cfg: dict) -> None:
    import json as _json
    lay = cfg.get("layers") or {}
    settings.setValue(WCS_OVERLAY_LAYERS_KEY,
                      _json.dumps({k: bool(lay.get(k, False)) for k in OVERLAY_LAYERS}))
    for k, d in WCS_OVERLAY_OPTION_DEFAULTS.items():
        settings.setValue(f"wcs_chart/{k}", float(cfg.get(k, d)))


def wcs_overlay_summary(cfg: dict) -> str:
    """Short description of the chosen layers, for the Settings page."""
    lay = cfg.get("layers") or {}
    names = {k: n for k, n, _d, _on in LAYERS}
    parts, done = [], set()
    for g, keys in WCS_OVERLAY_GROUPS.items():
        if all(lay.get(k) for k in keys):
            parts.append(QCoreApplication.translate("SkychartEngine", _WCS_OVERLAY_GROUP_NAMES[g]))
            done.update(keys)
    for k in OVERLAY_LAYERS:
        if lay.get(k) and k not in done:
            parts.append(QCoreApplication.translate("SkychartEngine", names.get(k, k)))
    return ", ".join(parts) if parts else _tr("None")


def paint_wcs_overlay(painter: QPainter, wcs, w_full: int, h_full: int, zoom: float,
                      data: "ChartData", *, constellations=True, dso=True, star_names=True,
                      layers: dict | None = None,
                      dso_mag=None, px_per_mm: float = 3.8, text_scale: float = 1.6,
                      graphics_scale: float = 1.3, log=print) -> dict:
    """
    Paint chart layers onto an image view's pixmap, the image drawn `zoom` times
    its full size (pixel x lands at x * zoom, the view grid's own mapping).

    Positions follow the zoom; text and symbols do not: px_per_mm fixes how many
    screen pixels a chart millimetre is, so labels stay the same size on screen
    and the label placer declutters for each zoom level -- zooming in shows more.
    Annotation only: no star discs, nebula fills or Milky Way; the image has them.
    Returns the renderer's info dict.

    `layers` ({key: on}, keys in OVERLAY_LAYERS) picks layers one by one and
    overrides the three group switches. Either way every layer is given an
    explicit on/off: overlay_params() fills a missing key from
    OVERLAY_DEFAULTS, so a group switched off used to come back on.
    """
    if layers is not None:
        lay = {k: bool(layers.get(k, False)) for k in OVERLAY_LAYERS}
    else:
        lay = {k: False for k in OVERLAY_LAYERS}
        for g, on in (("constellations", constellations), ("dso", dso),
                      ("stars", star_names)):
            if on:
                lay.update({k: True for k in WCS_OVERLAY_GROUPS[g]})
    P = overlay_params(lay, text_scale=text_scale, graphics_scale=graphics_scale)
    P = replace(P, catalog_ids=False)
    if dso_mag is not None:
        P = replace(P, dso_mag_auto=False, dso_mag=float(dso_mag))
    k = float(px_per_mm)
    proj = WcsProjection(wcs, w_full, h_full, mm_per_px=float(zoom) / k)
    r = ChartRenderer(P, data, log, projection=proj)
    painter.save()
    try:
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        painter.scale(k, k)
        r.render(painter)
    finally:
        painter.restore()
    return r.info


def qimage_to_array(img: QImage) -> np.ndarray:
    im = img.convertToFormat(QImage.Format.Format_RGB888)
    w, h, bpl = im.width(), im.height(), im.bytesPerLine()
    ptr = im.constBits()
    ptr.setsize(h * bpl)
    a = np.frombuffer(ptr, dtype=np.uint8).reshape(h, bpl)[:, : w * 3].reshape(h, w, 3)
    return (a.astype(np.float32) / 255.0).copy()
