# src/setiastro/saspro/wimi_sources.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""
Every catalog What's In My Image can search, local and online, behind one
interface -- and the cross-match that merges their hits into one row per object.

A source is a function (Query) -> list of hits. A hit is a WIMI result dict
(the keys the markers, the results table, the CSV, the 3D view and the H-R
diagram already read: ra, dec, name, diameter, short_type, long_type,
redshift, parallax_mas, distance_ly, Vmag, ...) plus what the merge needs:
the catalog it came from, its other names, and how far its position may be
off. short_type is always a SIMBAD object-type code, so WIMI's colours,
legend and object-type filter work for every source.

No Qt widgets here: sources run on worker threads (wimi_search.py drives
them) and the module can be exercised on its own.

Sources take their data where it lives. The big surveys come from their home
archives (Gaia from the local library or ESA, 2MASS / WISE from IRSA, TIC and
GALEX from MAST, X-ray from HEASARC, galaxies from NED), the rest from VizieR
through cds_health's mirror selection. VizieR mirrors are partial and CDS has
outages (2026-12-02: the primary was down and the Harvard mirror timed out on
Gaia, 2MASS, AllWISE and TIC), so a search that leaned on VizieR alone lost
most of its catalogs whenever Strasbourg did.
"""
from __future__ import annotations

import csv
import math
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

try:                                    # only for translatable labels; no widgets
    from PyQt6.QtCore import QT_TRANSLATE_NOOP
except Exception:                       # pragma: no cover
    def QT_TRANSLATE_NOOP(_ctx, s):     # noqa: N802
        return s

_CTX = "WimiSources"
NA = "N/A"


# ─────────────────────────────────────────────────────────────────────────────
# Query, hits, small helpers
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Query:
    """One search: a cone, and what the sources may assume about it."""
    ra: float
    dec: float
    radius_deg: float
    max_rows: int = 5000                       # per source
    otypes: Optional[frozenset] = None         # SIMBAD otype filter; None = every type
    cancel: threading.Event = field(default_factory=threading.Event)
    log: Callable[[str], None] = print

    def cancelled(self) -> bool:
        return self.cancel.is_set()


def _num(v):
    """float(v), or None for masked / empty / non-numeric / non-finite."""
    try:
        if v is None or np.ma.is_masked(v):
            return None
        if isinstance(v, (bytes, bytearray)):
            v = v.decode("utf-8", "replace")
        if isinstance(v, str):
            v = v.strip()
            if not v or v in ("--", "nan", "NaN", "None"):
                return None
        f = float(v)
        return f if math.isfinite(f) else None
    except Exception:
        return None


def _txt(v) -> str:
    try:
        if v is None or np.ma.is_masked(v):
            return ""
        if isinstance(v, (bytes, bytearray)):
            v = v.decode("utf-8", "replace")
        s = str(v).strip()
        return "" if s in ("--", "nan", "None") else s
    except Exception:
        return ""


def clean_name(s: str) -> str:
    """'NGC   891' -> 'NGC 891' (SIMBAD pads its identifiers)."""
    return re.sub(r"\s+", " ", (s or "").strip())


def id_key(s: str) -> str:
    """Name -> key two catalogs agree on: the sky chart's canonical form for the
    deep-sky catalogs ('Sh 2-155' -> 'SH2-155', 'NGC 0891' -> 'NGC891'), else the
    name upper-cased without blanks ('MCG +07-05-046' -> 'MCG+07-05-046')."""
    s = clean_name(s)
    if not s:
        return ""
    if s.upper().startswith("NAME "):
        s = s[5:]
    try:
        from setiastro.saspro.skychart_engine import canon_id
        k = canon_id(s)
        if k:
            return k
    except Exception:
        pass
    k = re.sub(r"\s+", "", s).upper()
    # leading zeros are padding: NED 'NGC 0891 GROUP' is SIMBAD 'NGC 891 Group'
    return re.sub(r"(?<![\d.])0+(?=\d)", "", k)


def sep_arcsec(ra1, dec1, ra2, dec2):
    """Angular separation(s) in arcsec; numpy-friendly."""
    r1, d1, r2, d2 = (np.radians(x) for x in (ra1, dec1, ra2, dec2))
    s = (np.sin((d2 - d1) / 2) ** 2
         + np.cos(d1) * np.cos(d2) * np.sin((r2 - r1) / 2) ** 2)
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(s, 0, 1)))) * 3600.0


def _in_cone(ra, dec, q: Query):
    """Boolean mask of the points (numpy arrays) inside the query cone."""
    ra = np.asarray(ra, dtype=float)
    dec = np.asarray(dec, dtype=float)
    ok = np.isfinite(ra) & np.isfinite(dec)
    box = ok & (np.abs(dec - q.dec) <= q.radius_deg)
    out = np.zeros(ra.shape, dtype=bool)
    if box.any():
        out[box] = sep_arcsec(q.ra, q.dec, ra[box], dec[box]) <= q.radius_deg * 3600.0
    return out


def _size_display(maj):
    if maj is None:
        return NA
    return f"{maj:.2f}'" if maj >= 1.0 else f"{maj * 60.0:.1f}\""


def _mag_display(v, band=""):
    if v is None:
        return ""
    return f"{v:.2f}" + (f" {band}" if band and band not in ("V",) else "")


def comoving_gly(z):
    """Comoving distance in Gly for redshift z (flat LCDM, WIMI's own constants),
    or None. Same model as wimi.calculate_comoving_distance."""
    if z is None or z <= 0:
        return None
    H0, WM, WV = 69.6, 0.286, 0.714
    c = 299792.458
    WR = 4.165e-5 / (H0 / 100) ** 2
    WK = 1 - WM - WR - WV
    az = 1.0 / (1 + z)
    n = 1000
    DCMR = 0.0
    for i in range(n):
        a = az + (1 - az) * (i + 0.5) / n
        adot = math.sqrt(WK + (WM / a) + (WR / (a * a)) + (WV * a * a))
        DCMR += 1.0 / (a * adot)
    DCMR = (1.0 - az) * DCMR / n
    return (c / H0) * DCMR * 3.262e-3


def make_hit(src: "Source", *, ra, dec, name, otype, long_type="", aliases=(),
             mag=None, band="V", bmag=None, vmag=None, maj=None, mnr=None, pa=None,
             z=None, plx=None, dist_ly=None, sptype="", common="", extra=None) -> dict:
    """A WIMI result dict for one catalog row. Missing values are WIMI's 'N/A'."""
    name = clean_name(name)
    if vmag is None and band == "V":
        vmag = mag
    dist_text = NA
    dist_val = NA
    plx_val = NA
    z_val = NA
    if plx is not None and plx > 0:
        plx_val = float(plx)
        d = 1000.0 / plx * 3.261563777
        dist_val = d
        dist_text = f"{d:.1f} ly"
    elif dist_ly is not None and dist_ly > 0:
        dist_val = float(dist_ly)
        dist_text = f"{dist_ly:.1f} ly"
    if z is not None:
        z_val = float(z)
        if dist_val == NA:
            g = comoving_gly(z)
            if g is not None:
                dist_val = g * 1e9
                dist_text = round(g, 9)
    hit = {
        "ra": float(ra), "dec": float(dec), "name": name,
        "diameter": maj if maj is not None else NA,
        "minor_arcmin": mnr, "pa_deg": pa,
        "diameter_display": _size_display(maj), "diameter_unit": "arcmin",
        "short_type": otype or "?",
        "long_type": long_type or "",
        "redshift": z_val, "comoving_distance": dist_text, "distance_ly": dist_val,
        "parallax_mas": plx_val,
        "Bmag": bmag, "Vmag": vmag, "mag": mag, "mag_band": band,
        "mag_display": _mag_display(mag, band),
        "spectral_type": sptype or None, "absolute_mag": None,
        "source": src.provider_label, "catalog": src.label, "catalogs": [src.label],
        "source_key": src.key,
        "aliases": [clean_name(a) for a in aliases if a and clean_name(a) != name],
        "common_name": common or "",
        "pos_err": float(src.pos_err), "priority": src.priority,
    }
    if plx is not None and plx > 0 and vmag is not None:
        hit["absolute_mag"] = vmag - (5 * math.log10(1000.0 / plx) - 5)
    if extra:
        hit.update(extra)
    return hit


# ─────────────────────────────────────────────────────────────────────────────
# Sources
# ─────────────────────────────────────────────────────────────────────────────
# Providers: the label WIMI keys websites and the status panel on.
PROVIDERS = {
    "local": "Local", "simbad": "Simbad", "ned": "NED", "vizier": "Vizier",
    "irsa": "IRSA", "mast": "MAST", "heasarc": "HEASARC", "gaia": "Gaia",
    "sdss": "SDSS", "nexsci": "NASA Exoplanet Archive",
}
# How many of a provider's sources may query at once. One astroquery class per
# provider is shared module state, and archives throttle bursts (ESA's Gaia
# archive answered 429 to a single small cone on 2026-12-02).
PROVIDER_CONCURRENCY = {"local": 4, "simbad": 1, "ned": 1, "vizier": 4, "irsa": 2,
                        "mast": 2, "heasarc": 1, "gaia": 1, "sdss": 1, "nexsci": 1}

# Categories, in the order the catalog picker shows them.
CATEGORIES = [
    ("deepsky", QT_TRANSLATE_NOOP(_CTX, "Deep-sky catalogs")),
    ("galaxies", QT_TRANSLATE_NOOP(_CTX, "Galaxies & quasars")),
    ("clusters", QT_TRANSLATE_NOOP(_CTX, "Star clusters")),
    ("nebulae", QT_TRANSLATE_NOOP(_CTX, "Nebulae")),
    ("stars", QT_TRANSLATE_NOOP(_CTX, "Stars")),
    ("variables", QT_TRANSLATE_NOOP(_CTX, "Variable & double stars, exoplanets")),
    ("infrared", QT_TRANSLATE_NOOP(_CTX, "Infrared & ultraviolet")),
    ("xray", QT_TRANSLATE_NOOP(_CTX, "X-ray & gamma-ray")),
    ("radio", QT_TRANSLATE_NOOP(_CTX, "Radio")),
]


@dataclass
class Source:
    key: str
    label: str                  # catalog name: never translated
    provider: str               # PROVIDERS key
    category: str               # CATEGORIES key
    desc: str                   # QT_TRANSLATE_NOOP'd, shown as the tooltip
    run: Callable[["Source", Query], list] = None
    pos_err: float = 2.0        # arcsec: how far this catalog's positions may be off
    priority: int = 50          # lower wins the row's name and values in a merge
    point: bool = False         # a point-source survey: brightest rows first, capped
    max_radius_deg: Optional[float] = None   # cone limit (bigger cones are clipped)
    timeout: float = 90.0
    cfg: dict = field(default_factory=dict)
    available: Callable[[], bool] = None     # e.g. the local Gaia library is installed

    @property
    def provider_label(self) -> str:
        return PROVIDERS.get(self.provider, self.provider)

    def is_available(self) -> bool:
        try:
            return True if self.available is None else bool(self.available())
        except Exception:
            return False

    def query(self, q: Query) -> list:
        if self.max_radius_deg is not None and q.radius_deg > self.max_radius_deg:
            q = Query(q.ra, q.dec, self.max_radius_deg, q.max_rows, q.otypes, q.cancel, q.log)
        return self.run(self, q) or []


SOURCES: list = []
_BY_KEY: dict = {}


def _add(src: Source):
    SOURCES.append(src)
    _BY_KEY[src.key] = src
    return src


def source(key: str) -> Optional[Source]:
    return _BY_KEY.get(key)


# ── local: the sky chart's catalogs ───────────────────────────────────────────
_LOCAL_LOCK = threading.Lock()
_LOCAL = {}


def _local(name: str, build: Callable):
    """Build a local table once (thread-safe) and keep it."""
    with _LOCAL_LOCK:
        if name not in _LOCAL:
            _LOCAL[name] = build()
        return _LOCAL[name]


def _skychart_dir():
    from setiastro.saspro.skychart_engine import data_dir
    return data_dir()


# OpenNGC type -> SIMBAD otype, and the long type WIMI shows
_ONGC_OTYPE = {
    "G": ("G", "Galaxy"), "GPair": ("PaG", "Pair of galaxies"),
    "GTrpl": ("GrG", "Triplet of galaxies"), "GGroup": ("GrG", "Group of galaxies"),
    "OCl": ("OpC", "Open cluster"), "GCl": ("GlC", "Globular cluster"),
    "Cl+N": ("Cl*", "Star cluster with nebula"), "*Ass": ("As*", "Stellar association"),
    "PN": ("PN", "Planetary nebula"), "Neb": ("GNe", "Nebula"), "HII": ("HII", "HII region"),
    "EmN": ("EmO", "Emission nebula"), "RfN": ("RNe", "Reflection nebula"),
    "SNR": ("SNR", "Supernova remnant"), "DrkN": ("DNe", "Dark nebula"),
    "*": ("*", "Star"), "**": ("**", "Double star"), "Nova": ("No*", "Nova"),
    "Other": ("?", "Other object"),
}


def _sex(s: str) -> Optional[float]:
    s = (s or "").strip()
    if not s:
        return None
    try:
        sign = -1.0 if s.startswith("-") else 1.0
        p = [float(x) for x in re.split(r"[:\s]+", s.lstrip("+-")) if x]
        while len(p) < 3:
            p.append(0.0)
        return sign * (p[0] + p[1] / 60.0 + p[2] / 3600.0)
    except Exception:
        return None


def _ongc_display(raw: str) -> str:
    """'NGC0891' -> 'NGC 891', 'IC0342' -> 'IC 342', 'B033' -> 'B 33', 'Mel022' -> 'Mel 22'."""
    m = re.match(r"^([A-Za-z]+)\s*0*(\d+)(.*)$", raw.strip())
    if not m:
        return raw.strip()
    pre, num, rest = m.group(1), m.group(2), m.group(3).strip()
    if pre == "C" and not rest:
        return f"Caldwell {num}"
    return f"{pre} {num}{rest}"


def _build_openngc():
    rows = []
    d = _skychart_dir()
    for fn in ("NGC.csv", "addendum.csv"):
        p = d / fn
        if not p.exists():
            continue
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter=";"):
                t = r.get("Type", "")
                if t in ("Dup", "NonEx") or t not in _ONGC_OTYPE:
                    continue
                ra, dec = _sex(r.get("RA", "")), _sex(r.get("Dec", ""))
                if ra is None or dec is None:
                    continue
                ra *= 15.0
                raw = r["Name"].strip()
                m = re.match(r"^([A-Za-z]+)\s*0*(\d+)\s*(.*)$", raw)
                if m and m.group(3) and not re.fullmatch(r"[A-Za-z]", m.group(3).strip()):
                    continue                    # 'NGC1234 NED02' sub-components
                desig = _ongc_display(raw)
                aliases = [desig]
                mnum = (r.get("M") or "").strip()
                name = f"M {int(mnum)}" if mnum else desig
                for ident in (r.get("Identifiers") or "").split(","):
                    ident = ident.strip()
                    if ident:
                        cm = re.fullmatch(r"C\s*0*(\d+)", ident)
                        aliases.append(f"Caldwell {int(cm.group(1))}" if cm else ident)
                for k in ("NGC", "IC"):
                    for n in (r.get(k) or "").split(","):
                        n = n.strip()
                        if n:
                            aliases.append(f"{k} {n.lstrip('0') or n}")
                common = (r.get("Common names") or "").split(",")[0].strip()
                otype, lt = _ONGC_OTYPE[t]
                hub = (r.get("Hubble") or "").strip()
                if hub and otype in ("G", "PaG"):
                    lt = f"{lt} ({hub})"
                v, b = _num(r.get("V-Mag")), _num(r.get("B-Mag"))
                maj, mnr = _num(r.get("MajAx")), _num(r.get("MinAx"))
                rows.append(dict(ra=ra, dec=dec, name=name, otype=otype, lt=lt, aliases=aliases,
                                 v=v, b=b, maj=maj, mnr=mnr if mnr is not None else maj,
                                 pa=_num(r.get("PosAng")), z=_num(r.get("Redshift")),
                                 common=common, addendum=(fn != "NGC.csv")))
    ra = np.array([r["ra"] for r in rows])
    dec = np.array([r["dec"] for r in rows])
    return rows, ra, dec


def _run_openngc(src, q):
    rows, ra, dec = _local("openngc", _build_openngc)
    out = []
    for i in np.nonzero(_in_cone(ra, dec, q))[0]:
        r = rows[i]
        mag, band = (r["v"], "V") if r["v"] is not None else (r["b"], "B")
        out.append(make_hit(src, ra=r["ra"], dec=r["dec"], name=r["name"], otype=r["otype"],
                            long_type=r["lt"], aliases=r["aliases"], mag=mag, band=band,
                            bmag=r["b"], vmag=r["v"], maj=r["maj"], mnr=r["mnr"], pa=r["pa"],
                            z=r["z"], common=r["common"]))
    return out


# SASpro's own celestial_catalog.csv: Sharpless, LBN, LDN, Abell, PNG, Arp (and Caldwell)
_SAS_CATS = {"Sharpless": ("HII", "HII region (Sharpless)"),
             "LBN": ("GNe", "Bright nebula (Lynds)"), "LDN": ("DNe", "Dark nebula (Lynds)"),
             "Abell": ("ClG", "Galaxy cluster (Abell)"), "PNG": ("PN", "Planetary nebula"),
             "Arp": ("IG", "Peculiar galaxy (Arp)")}
_SAS_TYPE_OTYPE = {"bright nebula": "GNe", "hii region": "HII", "dark nebula": "DNe",
                   "reflection nebula": "RNe", "planetary nebula": "PN", "true pn": "PN",
                   "likely pn": "PN", "possible pn": "PN?", "supernova remnant": "SNR",
                   "galaxy cluster": "ClG", "peculiar galaxy": "IG", "galaxy": "G",
                   "open cluster": "OpC", "globular cluster": "GlC", "cluster nebulosity": "Cl*"}


def _sas_name(cat, raw):
    raw = clean_name(raw)
    m = re.match(r"^(SH2|LBN|LDN|ARP|ABELL|ACO)\s*-?\s*0*(\d+)\s*([A-Za-z]?)$", raw, re.I)
    if m:
        pre = {"SH2": "Sh2-", "LBN": "LBN ", "LDN": "LDN ", "ARP": "Arp ",
               "ABELL": "Abell ", "ACO": "Abell "}[m.group(1).upper()]
        return f"{pre}{m.group(2)}{m.group(3)}"
    return raw


def _build_saspro():
    from setiastro.saspro.resources import get_data_path
    from pathlib import Path
    p = Path(get_data_path("data/catalogs/celestial_catalog.csv"))
    rows = []
    if p.exists():
        with open(p, newline="", encoding="utf-8", errors="replace") as f:
            for r in csv.DictReader(f):
                cat = (r.get("Catalog") or "").strip()
                if cat not in _SAS_CATS:
                    continue
                ra, dec = _num(r.get("RA")), _num(r.get("Dec"))
                if ra is None or dec is None:
                    continue
                typ = (r.get("Type") or "").strip()
                otype = _SAS_TYPE_OTYPE.get(typ.lower(), _SAS_CATS[cat][0])
                if cat == "PNG" and typ and typ not in ("Planetary Nebula", "True PN", "Likely PN",
                                                         "Possible PN"):
                    continue
                maj = mnr = None
                info = (r.get("Info") or "").strip()
                if cat != "Abell" and re.fullmatch(r"[\d.]+(\s*x\s*[\d.]+)?(\s*arc\s*min)?", info):
                    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", info)]
                    maj = nums[0]
                    mnr = nums[1] if len(nums) > 1 else maj
                alt = [a.strip() for a in re.split(r"[,/;]", r.get("Alt Name") or "") if a.strip()]
                rows.append(dict(cat=cat, ra=ra, dec=dec, name=_sas_name(cat, r.get("Name") or ""),
                                 otype=otype, lt=typ or _SAS_CATS[cat][1], aliases=alt,
                                 mag=_num(r.get("Magnitude")), maj=maj, mnr=mnr))
    ra = np.array([r["ra"] for r in rows])
    dec = np.array([r["dec"] for r in rows])
    return rows, ra, dec


def _run_saspro(src, q):
    rows, ra, dec = _local("saspro", _build_saspro)
    want = src.cfg["cat"]
    out = []
    for i in np.nonzero(_in_cone(ra, dec, q))[0]:
        r = rows[i]
        if r["cat"] != want:
            continue
        out.append(make_hit(src, ra=r["ra"], dec=r["dec"], name=r["name"], otype=r["otype"],
                            long_type=r["lt"], aliases=r["aliases"], mag=r["mag"],
                            maj=r["maj"], mnr=r["mnr"]))
    return out


_CHART_LOCK = threading.Lock()


def _chart():
    """The sky chart's loaded catalogs (shared with the Finder Chart / WIMS)."""
    with _CHART_LOCK:
        from setiastro.saspro import skychart_engine as sce
        return sce.get_data(log=lambda _m: None)


_KIND_OTYPE = {0: "G", 1: "GrG", 2: "OpC", 3: "GlC", 4: "PN", 5: "HII", 6: "Cl*",
               7: "RNe", 8: "DNe", 9: "As*"}


def _run_chart_extra(src, q):
    """vdB, Cederblad, RCW and the merged dark nebulae: the sky chart's rows
    (layer, label, ra, dec, mag, maj, min, pa, kind, common, aliases)."""
    data = _chart()
    rows = data.extra.get(src.cfg["layer"]) or []
    if not rows:
        return []
    key = f"chart:{src.cfg['layer']}"

    def build():
        return (np.array([r[2] for r in rows], dtype=float),
                np.array([r[3] for r in rows], dtype=float))
    ra, dec = _local(key, build)
    out = []
    for i in np.nonzero(_in_cone(ra, dec, q))[0]:
        r = rows[i]
        maj = r[5] if r[5] == r[5] else None
        mnr = r[6] if r[6] == r[6] else maj
        name = r[1]
        if src.cfg["layer"] == "RCW":
            name = re.sub(r"^RCW\s*", "RCW ", name)
        out.append(make_hit(src, ra=r[2], dec=r[3], name=name,
                            otype=src.cfg.get("otype") or _KIND_OTYPE.get(r[8], "GNe"),
                            long_type=src.cfg.get("lt", ""), aliases=list(r[10] or []),
                            mag=r[4] if r[4] == r[4] else None, maj=maj, mnr=mnr,
                            pa=r[7] if r[7] == r[7] else None, common=r[9] or ""))
    return out


def _bayer_text(bayer: str, con: str) -> str:
    """HYG 'Alp' / 'Alp-1' + 'Lyr' -> 'α Lyr' / 'α1 Lyr' (the sky chart's Greek table)."""
    from setiastro.saspro.skychart_engine import GREEK
    m = re.match(r"([A-Za-z]+)-?(\d*)", bayer or "")
    if not m:
        return ""
    g = GREEK.get(m.group(1).lower(), m.group(1))
    sup = m.group(2)
    return f"{g}{sup} {con}".strip()


def _run_hyg(src, q):
    data = _chart()
    out = []
    idx = np.nonzero(_in_cone(data.s_ra, data.s_dec, q))[0]
    if idx.size > q.max_rows:
        idx = idx[np.argsort(data.s_mag[idx])[:q.max_rows]]
    for i in idx:
        name_ = _txt(data.s_name[i])
        con = _txt(data.s_con[i])
        bay = _bayer_text(_txt(data.s_bayer[i]), con) if _txt(data.s_bayer[i]) else ""
        flam = _txt(data.s_flam[i])
        hd = int(data.s_hd[i]) if _num(data.s_hd[i]) else 0
        hip = int(data.s_hip[i]) if _num(data.s_hip[i]) else 0
        var = _txt(data.s_varname[i])
        if var and con and not var.endswith(con):
            var = f"{var} {con}"                       # GCVS names carry the constellation
        names = [n for n in (bay, f"{flam} {con}" if flam and flam != "0" else "",
                             f"HD {hd}" if hd else "", f"HIP {hip}" if hip else "", var) if n]
        desig = names[0] if names else f"HYG J{data.s_ra[i]:.4f}{data.s_dec[i]:+.4f}"
        otype = "V*" if bool(data.s_var[i]) else ("**" if bool(data.s_dbl[i]) else "*")
        ci = _num(data.s_ci[i])
        v = _num(data.s_mag[i])
        out.append(make_hit(src, ra=float(data.s_ra[i]), dec=float(data.s_dec[i]),
                            name=name_ or desig, otype=otype, long_type="Star",
                            aliases=names, mag=v, vmag=v,
                            bmag=(v + ci) if (v is not None and ci is not None) else None,
                            common=name_, extra={"bv": ci}))
    return out


def _gaia_lib_installed() -> bool:
    try:
        from setiastro.saspro.gaia_database import get_astro_library
        return bool(get_astro_library().installed_bands())
    except Exception:
        return False


def _run_gaia_local(src, q):
    from setiastro.saspro.gaia_database import get_astro_library
    lib = get_astro_library()
    cosd = max(1e-6, abs(math.cos(math.radians(q.dec))))
    r = q.radius_deg
    stars = lib.find_stars_in_box((q.ra - r / cosd) % 360.0, (q.ra + r / cosd) % 360.0,
                                  max(-90.0, q.dec - r), min(90.0, q.dec + r)) or []
    if not stars:
        return []
    ra = np.array([s.ra for s in stars], dtype=float)
    dec = np.array([s.dec for s in stars], dtype=float)
    g = np.array([s.gmag if s.gmag is not None else 99.0 for s in stars], dtype=float)
    idx = np.nonzero(_in_cone(ra, dec, q))[0]
    if idx.size > q.max_rows:
        idx = idx[np.argsort(g[idx])[:q.max_rows]]
    out = []
    for i in idx:
        s = stars[i]
        plx = _num(s.parallax)
        gm = _num(s.gmag)
        h = make_hit(src, ra=s.ra, dec=s.dec, name=f"Gaia DR3 {int(s.source_id)}", otype="*",
                     long_type="Star (Gaia DR3)", mag=gm, band="G", vmag=None,
                     plx=plx if (plx is not None and plx > 0.1) else None)
        if plx is not None and plx > 0.1 and gm is not None:
            h["absolute_mag"] = gm - 5.0 * (math.log10(1000.0 / plx) - 1.0)
        h["source"] = "GaiaLocal"
        out.append(h)
    return out


# ── SIMBAD ───────────────────────────────────────────────────────────────────
def _run_simbad(src, q):
    from setiastro.saspro import cds_health
    if not cds_health.simbad_available():
        raise RuntimeError("SIMBAD unavailable: " + cds_health.status_text())
    clause = ""
    if q.otypes:
        codes = ",".join("'" + c.replace("'", "''") + "'" for c in sorted(q.otypes))
        clause = f" AND b.otype IN ({codes})"
    adql = (f"SELECT TOP {int(q.max_rows)} b.main_id, b.ra, b.dec, b.otype, b.sp_type, "
            f"b.plx_value, b.rvz_redshift, b.galdim_majaxis, b.galdim_minaxis, b.galdim_angle, "
            f"f.B, f.V, f.G "
            f"FROM basic AS b LEFT JOIN allfluxes AS f ON f.oidref = b.oid "
            f"WHERE CONTAINS(POINT('ICRS', b.ra, b.dec), "
            f"CIRCLE('ICRS', {q.ra:.8f}, {q.dec:.8f}, {q.radius_deg:.8f})) = 1{clause}")
    table = None
    last = None
    for host in (cds_health.current_server(), *cds_health.MIRRORS):
        if q.cancelled():
            return []
        try:
            table = cds_health.query_tap_direct(adql, server=host, timeout=src.timeout)
            if table is not None:
                break
        except Exception as e:                       # noqa: BLE001
            last = e
    if table is None:
        raise RuntimeError(f"SIMBAD query failed: {last}")
    try:
        from setiastro.saspro import wimi as _w       # long names, when WIMI is loaded
        long_names = _w.otype_long_name_lookup
    except Exception:
        long_names = {}
    out = []
    for r in table:
        ra, dec = _num(r["ra"]), _num(r["dec"])
        if ra is None or dec is None:
            continue
        ot = _txt(r["otype"]) or "?"
        b, v, g = _num(r["B"]), _num(r["V"]), _num(r["G"])
        mag, band = (v, "V") if v is not None else ((g, "G") if g is not None else (b, "B"))
        z = _num(r["rvz_redshift"])
        plx = _num(r["plx_value"])
        out.append(make_hit(src, ra=ra, dec=dec, name=_txt(r["main_id"]), otype=ot,
                            long_type=long_names.get(ot, ot), mag=mag, band=band, bmag=b, vmag=v,
                            maj=_num(r["galdim_majaxis"]), mnr=_num(r["galdim_minaxis"]),
                            pa=_num(r["galdim_angle"]),
                            z=z if (plx is None or plx <= 0) else None,
                            plx=plx if (plx is not None and plx > 0) else None,
                            sptype=_txt(r["sp_type"])))
    return out


# ── NED ──────────────────────────────────────────────────────────────────────
_NED_OTYPE = {
    "G": ("G", "Galaxy"), "GPair": ("PaG", "Pair of galaxies"), "GTrpl": ("GrG", "Triplet of galaxies"),
    "GGroup": ("GrG", "Group of galaxies"), "GClstr": ("ClG", "Cluster of galaxies"),
    "QSO": ("QSO", "Quasar"), "Q_Lens": ("LeQ", "Lensed quasar"), "G_Lens": ("LeG", "Lensed galaxy"),
    "RadioS": ("Rad", "Radio source"), "IrS": ("IR", "Infrared source"), "UvS": ("UV", "UV source"),
    "XrayS": ("X", "X-ray source"), "GammaS": ("gam", "Gamma-ray source"),
    "VisS": ("?", "Visual source"), "*": ("*", "Star"), "**": ("**", "Double star"),
    "*Cl": ("Cl*", "Star cluster"), "WD*": ("WD*", "White dwarf"), "Nova": ("No*", "Nova"),
    "SN": ("SN*", "Supernova"), "SNR": ("SNR", "Supernova remnant"), "PN": ("PN", "Planetary nebula"),
    "HII": ("HII", "HII region"), "Neb": ("GNe", "Nebula"), "EmObj": ("EmO", "Emission object"),
    "C*": ("C*", "Carbon star"), "V*": ("V*", "Variable star"), "MCld": ("MoC", "Molecular cloud"),
    "Blue*": ("blu", "Blue object"), "EmLS": ("EmG", "Emission-line source"),
    "AbLS": ("?", "Absorption-line system"), "FrB": ("rB", "Fast radio burst"),
}


# The NED types worth a row. NED's objdir holds every detection it has merged --
# 10,619 of the 10,750 objects within 15' of NGC 891 have no type at all (WISE, GALEX,
# Spitzer detections), and the typed IR / UV / X-ray / radio ones have catalogs of
# their own here -- so only real objects are asked for, the best-studied first.
_NED_TYPES = ("G", "GPair", "GTrpl", "GGroup", "GClstr", "QSO", "Q_Lens", "G_Lens", "PN", "HII",
              "SNR", "SN", "Neb", "*Cl", "EmObj", "Nova", "MCld")
NED_TAP = "https://ned.ipac.caltech.edu/tap/"


def _run_ned(src, q):
    import pyvo
    types = ",".join(f"'{t}'" for t in _NED_TYPES)
    adql = (f"SELECT TOP {int(q.max_rows)} prefname, ra, dec, prefphytype, z, n_crosref "
            f"FROM NEDTAP.objdir WHERE CONTAINS(POINT('J2000', ra, dec), "
            f"CIRCLE('J2000', {q.ra:.8f}, {q.dec:.8f}, {q.radius_deg:.8f})) = 1 "
            f"AND prefphytype IN ({types}) ORDER BY n_crosref DESC")
    svc = pyvo.dal.TAPService(NED_TAP)
    t = svc.run_sync(adql, timeout=src.timeout).to_table()
    out = []
    for r in t:
        ra, dec = _num(r["ra"]), _num(r["dec"])
        if ra is None or dec is None:
            continue
        nt = _txt(r["prefphytype"])
        ot, lt = _NED_OTYPE.get(nt, ("?", nt or "Object"))
        if q.otypes and ot not in q.otypes:
            continue
        z = _num(r["z"])
        out.append(make_hit(src, ra=ra, dec=dec, name=_txt(r["prefname"]), otype=ot,
                            long_type=lt, z=z if (z is not None and ot not in ("*", "**")) else None,
                            vmag=None))
    return out


# ── VizieR: one generic reader, driven by the columns' UCDs ───────────────────
# VizieR sends UCD1 (ID_MAIN, EXTENSION_DIAM) or UCD1+ (meta.id;meta.main,
# phys.angSize) on every column (checked 2026-12-02), so one reader handles
# every catalog; cfg overrides cover the few that need it.
def _ucd(col) -> str:
    try:
        return str(col.meta.get("ucd") or "").lower()
    except Exception:
        return ""


def _find_col(t, *ucds, exclude=()):
    for u_ in ucds:
        for c in t.colnames:
            if c.startswith("_") or c in exclude:
                continue
            uc = _ucd(t[c])
            if uc == u_ or uc.startswith(u_ + ";") or (u_.endswith("*") and uc.startswith(u_[:-1])):
                return c
    return None


def _to_arcmin(col, v):
    """A size value in arcmin, from the column's unit."""
    if v is None:
        return None
    try:
        un = str(col.unit or "").strip().lower()
    except Exception:
        un = ""
    if un in ("arcsec", '"', "arcs"):
        return v / 60.0
    if un in ("deg", "degree", "degrees"):
        return v * 60.0
    if un.startswith("log(0.1arcmin)") or un.startswith("[0.1arcmin]"):
        return 0.1 * 10 ** v
    return v


def _vizier_client(src, q, sort=None, extra_cols=()):
    from astroquery.vizier import Vizier
    from setiastro.saspro import cds_health
    host = cds_health.prepare_vizier(timeout=src.timeout)
    if not host:
        raise RuntimeError("VizieR unavailable: " + cds_health.vizier_status_text())
    cols = ["*", "_RAJ2000", "_DEJ2000", *extra_cols]
    if sort:
        cols.append("+" + sort)
    v = Vizier(columns=cols, row_limit=int(q.max_rows), timeout=src.timeout)
    cds_health.point_vizier(v, host)
    return v, host


def _run_vizier(src, q):
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from setiastro.saspro import cds_health
    cfg = src.cfg
    ids = cfg["id"] if isinstance(cfg["id"], (list, tuple)) else [cfg["id"]]
    coord = SkyCoord(q.ra, q.dec, unit="deg")
    res = None
    last = None
    for cid in ids:
        for attempt in (1, 2):
            if q.cancelled():
                return []
            try:
                v, _host = _vizier_client(src, q, sort=cfg.get("sort"), extra_cols=cfg.get("cols", ()))
                res = v.query_region(coord, radius=q.radius_deg * u.deg, catalog=cid)
                break
            except Exception as e:                   # noqa: BLE001
                last = e
                if cds_health.note_vizier_failure(e, context=f"wimi/{cid}") or attempt == 2:
                    res = None
                    break
        if res is not None and len(res):
            break
    if res is None:
        if last is not None:
            raise RuntimeError(f"VizieR {ids[0]}: {type(last).__name__}: {last}")
        return []
    want = cfg.get("table")
    tables = [res[k] for k in res.keys() if (not want or want in k)] or [res[k] for k in res.keys()]
    out = []
    for t in tables[:1]:
        def col(name, *ucds):
            """The configured column if this table has it, else one found by UCD."""
            if name and name in t.colnames:
                return name
            return _find_col(t, *ucds) if ucds else None
        idc = col(cfg.get("idcol"), "id_main", "meta.id;meta.main", "meta.id")
        magc = col(cfg.get("mag"), "phot_mag_v", "phot.mag;em.opt.v", "phot_mag_g",
                   "phot.mag;em.opt.r", "phot_mag_b", "phot.mag;em.opt.b", "phot_mag*", "phot.mag*")
        sizec = col(cfg.get("size"), "extension_diam", "phys.angsize")
        radc = None if sizec else col(cfg.get("radius"), "extension_rad", "phys.angsize;src")
        minc = col(cfg.get("minor"), "extension_min", "phys.angsize;arith.min")
        zc = col(cfg.get("z"), "redshift_hc", "src.redshift", "redshift*")
        # a velocity is a redshift only for something outside the Galaxy: a star
        # cluster's 5 km/s radial velocity is not z = 2e-5 and 0.25 Mly away
        czc = None if (zc or src.category != "galaxies") else col(
            cfg.get("cz"), "veloc_hc", "spect.dopplerveloc*", "veloc*")
        distc = col(cfg.get("dist"), "pos_gal_hc", "phys_distance_true", "pos.distance")
        plxc = col(cfg.get("plx"), "pos_parlx_trig", "pos.parallax.trig", "pos.parallax")
        spc = col(cfg.get("sptype"), "spect_type_mk", "src.sptype")
        typc = col(cfg.get("typecol"))
        altc = cfg.get("aliascols", ())
        for r in t:
            if len(out) >= q.max_rows:
                break
            ra, dec = _num(r["_RAJ2000"]), _num(r["_DEJ2000"])
            if ra is None or dec is None:
                continue
            raw = _txt(r[idc]) if idc else ""
            if callable(cfg.get("name")):
                name = cfg["name"](r, raw)
            elif raw:
                name = cfg.get("fmt", "{}").format(raw.replace("_", " ") if cfg.get("underscores") else raw)
            else:
                name = f"{src.label} J{ra:.5f}{dec:+.5f}"
            ot = cfg.get("otype", "?")
            lt = cfg.get("lt", "")
            if typc and typc in t.colnames and callable(cfg.get("typemap")):
                ot, lt = cfg["typemap"](_txt(r[typc]), ot, lt)
            if q.otypes and ot not in q.otypes:
                continue
            mag = _num(r[magc]) if magc else None
            maj = None
            if sizec:
                maj = _to_arcmin(t[sizec], _num(r[sizec]))
            elif radc:
                rv = _to_arcmin(t[radc], _num(r[radc]))
                maj = 2.0 * rv if rv is not None else None
            mnr = _to_arcmin(t[minc], _num(r[minc])) if minc else None
            if cfg.get("logr25") and maj is not None and "logR25" in t.colnames:
                lr = _num(r["logR25"])
                if lr is not None:
                    mnr = maj / (10 ** lr)
            z = _num(r[zc]) if zc else None
            if z is None and czc:
                cz = _num(r[czc])
                z = cz / 299792.458 if cz is not None else None
            plx = _num(r[plxc]) if plxc else None
            dist_ly = None
            if distc:
                dv = _num(r[distc])
                per = {"pc": 3.261563777, "kpc": 3261.563777, "mpc": 3.261563777e6}.get(
                    str(t[distc].unit or "").strip().lower())
                dist_ly = dv * per if (dv and per and dv > 0) else None
            aliases = []
            for ac in altc:
                if ac in t.colnames:
                    val = _txt(r[ac])
                    if val:      # HyperLEDA lists them space-separated: 'NGC891 UGC1831 ...'
                        aliases.extend(a.strip() for a in re.split(cfg.get("aliassplit", r"[,;]"), val)
                                       if a.strip())
            if callable(cfg.get("aliases")):
                aliases.extend(cfg["aliases"](r))
            out.append(make_hit(src, ra=ra, dec=dec, name=name, otype=ot, long_type=lt,
                                aliases=aliases, mag=mag, band=cfg.get("band", "V"),
                                maj=maj, mnr=mnr if mnr is not None else maj,
                                pa=_num(r["PA"]) if (cfg.get("pa") and "PA" in t.colnames) else None,
                                z=z, plx=plx if (plx is not None and plx > 0) else None,
                                dist_ly=dist_ly, sptype=_txt(r[spc]) if spc else "",
                                common=(cfg["common"](r) if callable(cfg.get("common")) else "")))
    return out


def _leda_type(code, ot, lt):
    return {"G": ("G", "Galaxy"), "M": ("GrG", "Multiple galaxy"),
            "MG": ("GrG", "Multiple galaxy"), "GM": ("GrG", "Galaxy in multiple system"),
            "R": ("Rad", "Radio source"), "S": ("*", "Star"),
            "Q": ("QSO", "Quasar")}.get(code.strip(), (ot, lt))


def _hr_type(code, ot, lt):
    return {"o": ("OpC", "Open cluster"), "m": ("MGr", "Moving group"),
            "g": ("GlC", "Globular cluster"), "r": ("OpC", "Open cluster (rejected?)")
            }.get(code.strip()[:1], (ot, lt))


def _vsx_type(code, ot, lt):
    return ("V*", f"Variable star ({code})" if code else "Variable star")


def _magakian_aliases(r):
    out = []
    for col, fmt in (("VdB", "vdB {}"), ("Ced", "Ced {}"), ("DG", "DG {}"), ("NGC/IC", "{}")):
        try:
            v = _txt(r[col])
        except Exception:
            v = ""
        if v:
            if col == "NGC/IC" and re.fullmatch(r"\d+[A-Za-z]?", v):
                v = f"NGC {v}"
            out.append(fmt.format(v))
    return out


def _green_common(r):
    try:
        return _txt(r["Names"]).split(",")[0].strip()
    except Exception:
        return ""


def _wds_name(r, raw):
    disc = ""
    try:
        disc = clean_name(_txt(r["Disc"]))
    except Exception:
        pass
    return f"WDS {raw}" + (f" ({disc})" if disc else "")


def _bsc_name(r, raw):
    try:
        nm = clean_name(_txt(r["Name"]))
    except Exception:
        nm = ""
    return nm or f"HR {raw}"


def _bsc_aliases(r):
    try:
        hr = _txt(r["HR"])
        return [f"HR {hr}"] if hr else []
    except Exception:
        return []


def _tyc_name(r, raw):
    try:
        return f"TYC {int(r['TYC1'])}-{int(r['TYC2'])}-{int(r['TYC3'])}"
    except Exception:
        return f"TYC {raw}"


# ── IRSA (TAP), MAST, HEASARC, ESA Gaia, SDSS, NASA Exoplanet Archive ─────────
def _run_irsa(src, q):
    from astroquery.ipac.irsa import Irsa
    cfg = src.cfg
    adql = (f"SELECT TOP {int(q.max_rows)} {cfg['select']} FROM {cfg['table']} "
            f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {q.ra:.8f}, {q.dec:.8f}, "
            f"{q.radius_deg:.8f})) = 1 ORDER BY {cfg['order']}")
    t = Irsa.query_tap(adql).to_table()
    out = []
    for r in t:
        ra, dec = _num(r["ra"]), _num(r["dec"])
        if ra is None or dec is None:
            continue
        mag = _num(r[cfg["mag"]])
        maj = None
        if cfg.get("size"):
            rad = _num(r[cfg["size"]])            # arcsec radius
            maj = 2.0 * rad / 60.0 if rad is not None else None
        out.append(make_hit(src, ra=ra, dec=dec, name=cfg["fmt"].format(_txt(r["designation"])),
                            otype=cfg["otype"], long_type=cfg["lt"], mag=mag, band=cfg["band"],
                            vmag=None, maj=maj))
    return out


def _run_mast_tic(src, q):
    from astroquery.mast import Catalogs
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    t = Catalogs.query_region(SkyCoord(q.ra, q.dec, unit="deg"), radius=q.radius_deg * u.deg,
                              catalog="TIC")
    if len(t) > q.max_rows:
        t.sort("Tmag")
        t = t[:q.max_rows]
    out = []
    for r in t:
        ra, dec = _num(r["ra"]), _num(r["dec"])
        if ra is None or dec is None:
            continue
        typ = _txt(r["objType"]).upper()
        ot = "G" if typ == "EXTENDED" else "*"
        plx = _num(r["plx"])
        al = []
        for col, fmt in (("HIP", "HIP {}"), ("TYC", "TYC {}"), ("GAIA", "Gaia DR2 {}"),
                         ("TWOMASS", "2MASS J{}")):
            v = _txt(r[col])
            if v:
                al.append(fmt.format(v))
        out.append(make_hit(src, ra=ra, dec=dec, name=f"TIC {_txt(r['ID'])}", otype=ot,
                            long_type="Star (TESS Input Catalog)" if ot == "*" else "Extended source",
                            aliases=al, mag=_num(r["Vmag"]) if _num(r["Vmag"]) is not None else _num(r["Tmag"]),
                            band="V" if _num(r["Vmag"]) is not None else "T",
                            bmag=_num(r["Bmag"]), vmag=_num(r["Vmag"]),
                            plx=plx if (plx is not None and plx > 0) else None,
                            extra={"Teff": _num(r["Teff"]) if "Teff" in r.colnames else None}))
    return out


def _run_mast_galex(src, q):
    from astroquery.mast import Catalogs
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    t = Catalogs.query_region(SkyCoord(q.ra, q.dec, unit="deg"), radius=q.radius_deg * u.deg,
                              catalog="Galex")
    if len(t) > q.max_rows:
        t.sort("nuv_mag")
        t = t[:q.max_rows]
    out = []
    for r in t:
        ra, dec = _num(r["ra"]), _num(r["dec"])
        if ra is None or dec is None:
            continue
        nm = _txt(r["IAUName"]) or f"GALEX J{ra:.5f}{dec:+.5f}"
        out.append(make_hit(src, ra=ra, dec=dec, name=nm, otype="UV", long_type="UV source (GALEX)",
                            mag=_num(r["nuv_mag"]), band="NUV", vmag=None))
    return out


def _run_heasarc(src, q):
    from astroquery.heasarc import Heasarc
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    t = Heasarc.query_region(SkyCoord(q.ra, q.dec, unit="deg"), catalog=src.cfg["catalog"],
                             radius=q.radius_deg * u.deg)
    out = []
    for r in t[:q.max_rows]:
        ra, dec = _num(r["ra"]), _num(r["dec"])
        if ra is None or dec is None:
            continue
        obs = _txt(r["observatory"]) if "observatory" in t.colnames else ""
        tab = _txt(r["database_table"]) if "database_table" in t.colnames else ""
        out.append(make_hit(src, ra=ra, dec=dec, name=_txt(r["name"]) or f"X J{ra:.5f}{dec:+.5f}",
                            otype=src.cfg.get("otype", "X"),
                            long_type=f"X-ray source ({obs or tab})" if (obs or tab) else "X-ray source",
                            vmag=None, extra={"xray_flux": _num(r["flux"]) if "flux" in t.colnames else None}))
    return out


def _run_gaia_esa(src, q):
    from astroquery.gaia import Gaia
    adql = (f"SELECT TOP {int(q.max_rows)} source_id, ra, dec, phot_g_mean_mag, parallax, bp_rp "
            f"FROM gaiadr3.gaia_source WHERE CONTAINS(POINT('ICRS', ra, dec), "
            f"CIRCLE('ICRS', {q.ra:.8f}, {q.dec:.8f}, {q.radius_deg:.8f})) = 1 "
            f"ORDER BY phot_g_mean_mag ASC")
    last = None
    for wait in (0, 4, 10):                  # the archive answers 429 to bursts
        if q.cancelled():
            return []
        if wait:
            time.sleep(wait)
        try:
            t = Gaia.launch_job_async(adql).get_results()     # sync jobs stop at 2,000 rows
            break
        except Exception as e:               # noqa: BLE001
            last = e
            if "429" not in str(e):
                raise
    else:
        raise RuntimeError(f"ESA Gaia archive: {last}")
    out = []
    for r in t:
        ra, dec = _num(r["ra"]), _num(r["dec"])
        if ra is None or dec is None:
            continue
        plx = _num(r["parallax"])
        out.append(make_hit(src, ra=ra, dec=dec, name=f"Gaia DR3 {_txt(r['source_id'])}", otype="*",
                            long_type="Star (Gaia DR3)", mag=_num(r["phot_g_mean_mag"]), band="G",
                            vmag=None, plx=plx if (plx is not None and plx > 0.1) else None,
                            extra={"bp_rp": _num(r["bp_rp"])}))
    return out


def _run_sdss(src, q):
    from astroquery.sdss import SDSS
    cosd = max(1e-6, math.cos(math.radians(q.dec)))
    r = q.radius_deg
    sql = (f"SELECT TOP {int(q.max_rows)} s.ra, s.dec, s.z, s.class, s.subclass, s.specObjID "
           f"FROM SpecObj AS s WHERE s.ra BETWEEN {q.ra - r / cosd:.7f} AND {q.ra + r / cosd:.7f} "
           f"AND s.dec BETWEEN {q.dec - r:.7f} AND {q.dec + r:.7f} AND s.zWarning = 0")
    t = SDSS.query_sql(sql, timeout=src.timeout)
    out = []
    if t is None:
        return out
    ra = np.array(t["ra"], dtype=float)
    dec = np.array(t["dec"], dtype=float)
    for i in np.nonzero(_in_cone(ra, dec, q))[0]:
        row = t[i]
        cls = _txt(row["class"]).upper()
        ot, lt = {"GALAXY": ("G", "Galaxy"), "QSO": ("QSO", "Quasar"),
                  "STAR": ("*", "Star")}.get(cls, ("?", cls.title()))
        sub = _txt(row["subclass"])
        z = _num(row["z"])
        out.append(make_hit(src, ra=float(ra[i]), dec=float(dec[i]),
                            name=f"SDSS J{float(ra[i]):.5f}{float(dec[i]):+.5f}", otype=ot,
                            long_type=f"{lt} ({sub})" if sub else lt,
                            z=z if ot != "*" else None, vmag=None))
    return out


def _run_exoplanets(src, q):
    from astroquery.ipac.nexsci.nasa_exoplanet_archive import NasaExoplanetArchive
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    t = NasaExoplanetArchive.query_region(table="pscomppars",
                                          coordinates=SkyCoord(q.ra, q.dec, unit="deg"),
                                          radius=q.radius_deg * u.deg)
    hosts = {}
    for r in t:
        host = _txt(r["hostname"])
        if not host:
            continue
        hosts.setdefault(host, []).append(r)
    out = []
    for host, rows in hosts.items():
        r = rows[0]
        ra, dec = _num(r["ra"]), _num(r["dec"])
        if ra is None or dec is None:
            continue
        planets = ", ".join(_txt(x["pl_name"]) for x in rows)
        dist_pc = _num(r["sy_dist"]) if "sy_dist" in t.colnames else None
        al = [a for a in (_txt(r["hd_name"]), _txt(r["hip_name"]), _txt(r["tic_id"]),
                          _txt(r["gaia_dr2_id"])) if a]
        out.append(make_hit(src, ra=ra, dec=dec, name=host, otype="*",
                            long_type=f"Planet host ({len(rows)} planet{'s' if len(rows) != 1 else ''}: {planets})",
                            aliases=al, mag=_num(r["sy_vmag"]) if "sy_vmag" in t.colnames else None,
                            dist_ly=dist_pc * 3.261563777 if dist_pc else None,
                            extra={"planets": planets}))
    return out


# ─────────────────────────────────────────────────────────────────────────────
# The catalog list
# ─────────────────────────────────────────────────────────────────────────────
def _T(s):
    return QT_TRANSLATE_NOOP(_CTX, s)


# local
_add(Source("openngc", "OpenNGC", "local", "deepsky",
            _T("NGC, IC and Messier objects with their cross-identifications (OpenNGC, "
               "Mattia Verga), and the addendum: Barnard, Melotte, Collinder, Caldwell...; "
               "installed with SASpro"),
            _run_openngc, pos_err=6.0, priority=10))
for _k, _lbl, _desc in (("Sharpless", "Sharpless", _T("Sharpless HII regions (SASpro catalog)")),
                        ("LBN", "LBN", _T("Lynds bright nebulae (SASpro catalog)")),
                        ("LDN", "LDN", _T("Lynds dark nebulae (SASpro catalog)")),
                        ("Abell", "Abell", _T("Abell galaxy clusters (SASpro catalog)")),
                        ("PNG", "PNG", _T("Galactic planetary nebulae (SASpro catalog)")),
                        ("Arp", "Arp", _T("Arp's Atlas of Peculiar Galaxies (SASpro catalog)"))):
    _add(Source(f"sas_{_k.lower()}", _lbl, "local",
                "galaxies" if _k in ("Abell", "Arp") else "nebulae", _desc, _run_saspro,
                pos_err=30.0, priority=20, cfg={"cat": _k}))
_add(Source("vdb", "vdB", "local", "nebulae", _T("Van den Bergh reflection nebulae (1966)"),
            _run_chart_extra, pos_err=30.0, priority=22, cfg={"layer": "vdB", "otype": "RNe",
                                                              "lt": "Reflection nebula"}))
_add(Source("ced", "Cederblad", "local", "nebulae", _T("Cederblad bright diffuse nebulae (1946)"),
            _run_chart_extra, pos_err=30.0, priority=23, cfg={"layer": "Ced", "lt": "Diffuse nebula"}))
_add(Source("rcw", "RCW", "local", "nebulae",
            _T("RCW southern H-alpha emission regions (1960), with Gum numbers"),
            _run_chart_extra, pos_err=60.0, priority=24, cfg={"layer": "RCW", "otype": "HII",
                                                              "lt": "H-alpha emission region"}))
_add(Source("darkneb", _T("Dark nebulae"), "local", "nebulae",
            _T("Dark nebulae of the whole sky merged from 21 catalogs: Barnard, Lynds, Sandqvist, "
               "Feitzinger & Stuwe... (Dutra & Bica 2002)"),
            _run_chart_extra, pos_err=60.0, priority=25, cfg={"layer": "DarkNeb", "otype": "DNe",
                                                              "lt": "Dark nebula"}))
_add(Source("hyg", "HYG", "local", "stars",
            _T("Bright stars with proper names, Bayer and Flamsteed designations, HD and HIP "
               "numbers (HYG 4.1); installed with SASpro"),
            _run_hyg, pos_err=2.0, priority=15, point=True))
_add(Source("gaia_local", "Gaia DR3 (local)", "local", "stars",
            _T("Stars from SASpro's local Gaia DR3 library (Settings > Gaia), brightest first"),
            _run_gaia_local, pos_err=1.0, priority=60, point=True, available=_gaia_lib_installed))

# CDS SIMBAD, NED
_add(Source("simbad", "SIMBAD", "simbad", "deepsky",
            _T("SIMBAD: every kind of object with its main identifier, type, magnitudes, "
               "size, parallax and redshift (CDS)"),
            _run_simbad, pos_err=2.0, priority=5, timeout=120.0))
_add(Source("ned", "NED", "ned", "galaxies",
            _T("NASA/IPAC Extragalactic Database: galaxies, quasars and extragalactic sources "
               "with redshifts (IPAC)"),
            _run_ned, pos_err=3.0, priority=8, max_radius_deg=1.0, timeout=120.0))

# VizieR (generic reader)
_VZ = [
    # key, label, category, desc, cfg, pos_err, priority, point
    ("leda", "HyperLEDA", "galaxies", _T("HyperLEDA: 3 million galaxies with sizes, axis ratios and "
                                         "morphological types (VII/237)"),
     dict(id="VII/237/pgc", fmt="PGC {}", otype="G", lt="Galaxy", size="logD25", logr25=True,
          pa=True, typecol="OType", typemap=_leda_type, aliascols=("ANames",), aliassplit=r"\s+"),
     5.0, 30, False),
    ("2mrs", "2MRS", "galaxies", _T("2MASS Redshift Survey: 44,000 bright galaxies with redshifts (J/ApJS/199/26)"),
     dict(id="J/ApJS/199/26/table3", fmt="2MASX J{}", otype="G", lt="Galaxy (2MRS)", mag="Ktmag",
          band="Ks", cz="cz"), 3.0, 32, False),
    ("6dfgs", "6dFGS", "galaxies", _T("6dF Galaxy Survey: southern galaxies with redshifts (VII/259)"),
     dict(id="VII/259/6dfgs", fmt="6dFGS {}", otype="G", lt="Galaxy (6dFGS)", mag="bJmag", band="bJ",
          cz="cz"), 3.0, 33, False),
    ("glade", "GLADE+", "galaxies", _T("GLADE+: 22 million galaxies and quasars with redshifts "
                                       "and luminosity distances (VII/291)"),
     dict(id="VII/291/gladep", otype="G", lt="Galaxy (GLADE+)", band="B"),
     3.0, 40, True),
    ("milliquas", "Milliquas", "galaxies", _T("Million Quasars catalog: quasars and AGN with "
                                              "redshifts (Flesch, VII/294)"),
     dict(id=["VII/294", "VII/290"], otype="QSO", lt="Quasar / AGN", band="R"), 2.0, 34, False),
    ("vcv", "Veron-Cetty", "galaxies", _T("Veron-Cetty & Veron quasars and active galaxies, 13th "
                                          "edition (VII/258)"),
     dict(id="VII/258/vv10", otype="AGN", lt="Active galaxy / quasar"), 3.0, 35, False),
    ("mcxc", "MCXC", "galaxies", _T("Meta-catalog of X-ray detected clusters of galaxies "
                                    "(J/A+A/534/A109)"),
     dict(id="J/A+A/534/A109/mcxc", fmt="MCXC {}", otype="ClG", lt="Cluster of galaxies (X-ray)"),
     60.0, 36, False),
    ("iras", "IRAS PSC", "infrared", _T("IRAS Point Source Catalog: far-infrared sources (II/125)"),
     dict(id="II/125/main", fmt="IRAS {}", otype="IR", lt="Infrared source (IRAS)"), 20.0, 70, False),
    ("hunt", "Hunt & Reffert", "clusters", _T("Hunt & Reffert 2023: 7,000 star clusters and moving "
                                              "groups from Gaia DR3, with distances (J/A+A/673/A114)"),
     dict(id="J/A+A/673/A114/clusters", otype="OpC", lt="Open cluster", radius="r50", underscores=True,
          typecol="Type", typemap=_hr_type, aliascols=("AllNames",)), 60.0, 26, False),
    ("harris", "Harris GC", "clusters", _T("Harris catalog of Milky Way globular clusters (VII/202)"),
     dict(id="VII/202/catalog", otype="GlC", lt="Globular cluster"), 30.0, 27, False),
    ("mwsc", "MWSC", "clusters", _T("Milky Way Star Clusters, Kharchenko et al. 2013 (J/A+A/558/A53)"),
     dict(id="J/A+A/558/A53/catalog", fmt="MWSC {}", otype="OpC", lt="Star cluster", radius="r1"), 60.0, 28, False),
    ("green", "Green SNR", "nebulae", _T("Green's catalog of Galactic supernova remnants, 2024 "
                                         "(VII/297)"),
     dict(id="VII/297/snrs", fmt="SNR {}", otype="SNR", lt="Supernova remnant", size="MajDiam",
          minor="MinDiam", common=_green_common, aliascols=("Names",)), 60.0, 21, False),
    ("wisehii", "WISE HII", "nebulae", _T("WISE catalog of Galactic HII regions (J/ApJS/212/1)"),
     dict(id="J/ApJS/212/1", fmt="WISE {}", otype="HII", lt="HII region (WISE)", radius="Rad"), 30.0, 37, False),
    ("magakian", "Magakian RN", "nebulae", _T("Magakian 2003: merged catalog of reflection nebulae, "
                                              "with vdB, Cederblad, DG and NGC/IC cross-identifications "
                                              "(J/A+A/399/141)"),
     dict(id="J/A+A/399/141/table1", idcol="Seq", fmt="GN {}", otype="RNe", lt="Reflection nebula",
          aliases=_magakian_aliases), 30.0, 38, False),
    ("sepn", "Strasbourg PN", "nebulae", _T("Strasbourg-ESO catalog of Galactic planetary nebulae "
                                            "(Acker 1992, V/84)"),
     dict(id="V/84/main", idcol="PNG", fmt="PN G{}", otype="PN", lt="Planetary nebula",
          aliascols=("Name",)), 10.0, 29, False),
    ("hip", "Hipparcos", "stars", _T("Hipparcos, new reduction: 118,000 bright stars with "
                                     "parallaxes (I/311)"),
     dict(id="I/311/hip2", fmt="HIP {}", otype="*", lt="Star (Hipparcos)", mag="Hpmag", band="Hp",
          sort="Hpmag"), 1.0, 41, True),
    ("tyc2", "Tycho-2", "stars", _T("Tycho-2: 2.5 million brightest stars (I/259)"),
     dict(id="I/259/tyc2", otype="*", lt="Star (Tycho-2)", mag="VTmag", band="VT", sort="VTmag",
          name=_tyc_name), 1.0, 45, True),
    ("bsc", "BSC", "stars", _T("Yale Bright Star Catalogue: the naked-eye stars (V/50)"),
     dict(id="V/50/catalog", idcol="HR", otype="*", lt="Star (Bright Star Catalogue)", mag="Vmag",
          sptype="SpType", name=_bsc_name, aliases=_bsc_aliases), 2.0, 16, True),
    ("gaia_vz", "Gaia DR3", "stars", _T("Gaia DR3 from VizieR, brightest first (I/355)"),
     dict(id="I/355/gaiadr3", idcol="Source", fmt="Gaia DR3 {}", otype="*", lt="Star (Gaia DR3)",
          mag="Gmag", band="G", sort="Gmag", plx="Plx"), 1.0, 61, True),
    ("ps1", "Pan-STARRS", "stars", _T("Pan-STARRS1 DR1: 1.9 billion sources, brightest first (II/349)"),
     dict(id="II/349/ps1", otype="*", lt="Source (Pan-STARRS)", mag="rmag", band="r", sort="rmag"),
     1.0, 65, True),
    ("vsx", "VSX", "variables", _T("AAVSO International Variable Star Index (B/vsx)"),
     dict(id="B/vsx/vsx", idcol="Name", otype="V*", lt="Variable star", typecol="Type",
          typemap=_vsx_type, band="V"), 2.0, 17, False),
    ("gcvs", "GCVS", "variables", _T("General Catalogue of Variable Stars (B/gcvs)"),
     dict(id="B/gcvs/gcvs_cat", otype="V*", lt="Variable star", typecol="VarType", typemap=_vsx_type),
     5.0, 18, False),
    ("wds", "WDS", "variables", _T("Washington Double Star Catalog (B/wds)"),
     dict(id="B/wds/wds", idcol="WDS", otype="**", lt="Double star", name=_wds_name, mag="mag1",
          band="V"), 3.0, 19, False),
    ("sb9", "SB9", "variables", _T("SB9: catalog of spectroscopic binary orbits (B/sb9)"),
     dict(id="B/sb9/main", fmt="SB9 {}", otype="SB*", lt="Spectroscopic binary", mag="mag1"),
     3.0, 42, False),
    ("nvss", "NVSS", "radio", _T("NRAO VLA Sky Survey at 1.4 GHz, north of -40 deg (VIII/65)"),
     dict(id="VIII/65/nvss", fmt="NVSS J{}", otype="Rad", lt="Radio source (NVSS)"), 10.0, 80, False),
    ("first", "FIRST", "radio", _T("FIRST: VLA survey of the sky at 20 cm (VIII/92)"),
     dict(id="VIII/92/first14", fmt="FIRST {}", otype="Rad", lt="Radio source (FIRST)"), 2.0, 81, False),
    ("sumss", "SUMSS", "radio", _T("Sydney University Molonglo Sky Survey at 843 MHz, the southern sky "
                                   "(VIII/81B)"),
     dict(id="VIII/81B/sumss212", otype="Rad", lt="Radio source (SUMSS)"), 10.0, 82, False),
    ("2rxs", "2RXS", "xray", _T("Second ROSAT all-sky survey source catalog (J/A+A/588/A103)"),
     dict(id="J/A+A/588/A103/cat2rxs", fmt="2RXS {}", otype="X", lt="X-ray source (ROSAT)"),
     20.0, 85, False),
    ("erass1", "eRASS1", "xray", _T("eROSITA all-sky survey, first release, western galactic "
                                    "hemisphere (J/A+A/682/A34)"),
     dict(id="J/A+A/682/A34/erass1-m", idcol="IAUName", otype="X", lt="X-ray source (eROSITA)"),
     6.0, 84, False),
    ("4xmm", "4XMM", "xray", _T("XMM-Newton serendipitous source catalog (IX/65)"),
     dict(id=["IX/69", "IX/65"], idcol="4XMM", fmt="4XMM {}", otype="X", lt="X-ray source (XMM-Newton)"),
     3.0, 83, False),
    ("csc2", "CSC 2", "xray", _T("Chandra Source Catalog, release 2 (IX/57)"),
     dict(id="IX/57/csc2master", idcol="2CXO", fmt="2CXO {}", otype="X", lt="X-ray source (Chandra)"),
     1.5, 86, False),
    ("4fgl", "Fermi 4FGL", "xray", _T("Fermi-LAT gamma-ray sources, 4FGL-DR3 (J/ApJS/260/53)"),
     dict(id="J/ApJS/260/53", fmt="4FGL {}", otype="gam", lt="Gamma-ray source (Fermi)"),
     300.0, 90, False),
]
for _key, _lbl, _cat, _desc, _cfg, _perr, _prio, _point in _VZ:
    _add(Source(_key, _lbl, "vizier", _cat, _desc, _run_vizier, pos_err=_perr, priority=_prio,
                point=_point, cfg=_cfg, max_radius_deg=(1.0 if _point else None)))

# home archives
_add(Source("2mass_psc", "2MASS PSC", "irsa", "infrared",
            _T("2MASS point sources in J, H and Ks, brightest first (IRSA)"), _run_irsa,
            pos_err=1.0, priority=55, point=True, max_radius_deg=1.0,
            cfg=dict(table="fp_psc", select="designation, ra, dec, j_m, h_m, k_m", order="j_m ASC",
                     mag="j_m", band="J", fmt="2MASS J{}", otype="*", lt="Infrared source (2MASS)")))
_add(Source("2mass_xsc", "2MASS XSC", "irsa", "galaxies",
            _T("2MASS extended sources: galaxies and nebulae in the near infrared (IRSA)"), _run_irsa,
            pos_err=3.0, priority=31, max_radius_deg=2.0,
            cfg=dict(table="fp_xsc", select="designation, ra, dec, k_m_k20fe, r_k20fe",
                     order="k_m_k20fe ASC", mag="k_m_k20fe", band="Ks", size="r_k20fe",
                     fmt="2MASX J{}", otype="G", lt="Extended infrared source (2MASS XSC)")))
_add(Source("allwise", "AllWISE", "irsa", "infrared",
            _T("AllWISE: mid-infrared sources at 3.4 to 22 microns, brightest first (IRSA)"), _run_irsa,
            pos_err=2.0, priority=72, point=True, max_radius_deg=1.0,
            cfg=dict(table="allwise_p3as_psd", select="designation, ra, dec, w1mpro, w2mpro",
                     order="w1mpro ASC", mag="w1mpro", band="W1", fmt="WISEA {}", otype="IR",
                     lt="Infrared source (WISE)")))
_add(Source("tic", "TIC", "mast", "stars",
            _T("TESS Input Catalog v8: stars with temperatures, cross-identified with Hipparcos, "
               "Tycho, 2MASS and Gaia (MAST)"), _run_mast_tic,
            pos_err=1.0, priority=50, point=True, max_radius_deg=0.5))
_add(Source("galex", "GALEX", "mast", "infrared",
            _T("GALEX: ultraviolet sources (MAST)"), _run_mast_galex,
            pos_err=4.0, priority=74, point=True, max_radius_deg=0.5))
_add(Source("heasarc_x", "HEASARC X-ray", "heasarc", "xray",
            _T("HEASARC master X-ray catalog: sources from Chandra, XMM-Newton, ROSAT, Swift and "
               "other missions (NASA HEASARC)"), _run_heasarc,
            pos_err=10.0, priority=87, max_radius_deg=1.0, cfg={"catalog": "xray"}))
_add(Source("gaia_esa", "Gaia DR3 (ESA)", "gaia", "stars",
            _T("Gaia DR3 from the ESA archive, brightest first"), _run_gaia_esa,
            pos_err=1.0, priority=62, point=True, max_radius_deg=1.0))
_add(Source("sdss_spec", "SDSS spectra", "sdss", "galaxies",
            _T("SDSS spectroscopic objects: galaxies, quasars and stars with measured redshifts "
               "(SkyServer)"), _run_sdss, pos_err=1.5, priority=39, max_radius_deg=1.0))
_add(Source("exoplanets", "Exoplanets", "nexsci", "variables",
            _T("Stars with confirmed planets (NASA Exoplanet Archive)"), _run_exoplanets,
            pos_err=2.0, priority=14))


# Presets: catalog sets the picker offers. "Quick" is the plain Search button.
PRESETS = {
    "quick": (_T("Quick"), ["openngc", "sas_sharpless", "sas_lbn", "sas_ldn", "sas_abell", "sas_png",
                            "sas_arp", "vdb", "ced", "rcw", "darkneb", "hyg", "simbad"]),
    "deep": (_T("Deep"), ["openngc", "sas_sharpless", "sas_lbn", "sas_ldn", "sas_abell", "sas_png",
                          "sas_arp", "vdb", "ced", "rcw", "darkneb", "hyg", "simbad", "ned", "leda",
                          "2mrs", "milliquas", "mcxc", "hunt", "harris", "green", "wisehii",
                          "magakian", "sepn", "bsc", "vsx", "wds", "exoplanets", "gaia_local",
                          "2mass_xsc", "sdss_spec"]),
    "galaxies": (_T("Galaxies"), ["openngc", "sas_abell", "sas_arp", "simbad", "ned", "leda", "2mrs",
                                  "6dfgs", "glade", "milliquas", "vcv", "mcxc", "2mass_xsc",
                                  "sdss_spec", "iras"]),
    "nebulae": (_T("Nebulae & clusters"), ["openngc", "sas_sharpless", "sas_lbn", "sas_ldn", "sas_png",
                                           "vdb", "ced", "rcw", "darkneb", "simbad", "hunt", "harris",
                                           "mwsc", "green", "wisehii", "magakian", "sepn"]),
    "stars": (_T("Stars"), ["hyg", "simbad", "gaia_local", "bsc", "hip", "tyc2", "tic", "vsx", "gcvs",
                            "wds", "sb9", "exoplanets"]),
    "highenergy": (_T("X-ray, gamma & radio"), ["simbad", "2rxs", "erass1", "4xmm", "csc2", "4fgl",
                                                "heasarc_x", "nvss", "first", "sumss"]),
    "everything": (_T("Everything"), [s.key for s in SOURCES]),
}
DEFAULT_PRESET = "deep"


# ─────────────────────────────────────────────────────────────────────────────
# Cross-match: hits -> one row per object
# ─────────────────────────────────────────────────────────────────────────────
_CATEGORY_LOOKUP: dict = {}

# WIMI's colour categories -> what may merge with what
_CLASS_OF_CATEGORY = {
    "Stars & Stellar": "star", "Binaries & Variables": "star",
    "Galaxies & AGN": "galaxy", "Gravitational Lensing": "galaxy",
    "Large-Scale Structure": "group", "Clusters & Associations": "cluster",
    "Nebulae & ISM": "nebula", "Regions & Clouds": "nebula",
}
_COMPATIBLE = {("galaxy", "group"), ("group", "galaxy"), ("cluster", "nebula"), ("nebula", "cluster")}


def set_category_lookup(otype_to_category: dict):
    """WIMI hands over OTYPE_TO_CATEGORY so the merge knows a star from a galaxy."""
    global _CATEGORY_LOOKUP
    _CATEGORY_LOOKUP = dict(otype_to_category or {})


def match_class(otype: str) -> str:
    if otype == "SNR":
        return "nebula"
    cat = _CATEGORY_LOOKUP.get(otype)
    if cat is None:
        o = (otype or "").strip()
        if o in ("G", "QSO", "AGN", "IG", "PaG", "GrG", "ClG"):
            return "galaxy" if o not in ("GrG", "ClG") else "group"
        if o in ("OpC", "GlC", "Cl*", "As*", "MGr"):
            return "cluster"
        if o in ("PN", "HII", "GNe", "RNe", "DNe", "EmO", "MoC", "ISM"):
            return "nebula"
        if "*" in o:
            return "star"
        return "any"
    return _CLASS_OF_CATEGORY.get(cat, "any")


def _compatible(a: str, b: str) -> bool:
    return a == b or a == "any" or b == "any" or (a, b) in _COMPATIBLE


def _keys_of(hit) -> set:
    out = set()
    for n in [hit.get("name", "")] + list(hit.get("aliases") or []):
        k = id_key(n)
        if k and len(k) >= 2 and not k.isdigit():     # 'M1' counts; a bare number does not
            out.add(k)
    return out


def _better(a, b):
    """The value to keep: a unless it is missing."""
    return b if (a is None or a == NA or a == "" or (isinstance(a, float) and not math.isfinite(a))) else a


def _xyz(ra, dec):
    ra = np.radians(np.asarray(ra, dtype=float))
    dec = np.radians(np.asarray(dec, dtype=float))
    c = np.cos(dec)
    return np.stack([c * np.cos(ra), c * np.sin(ra), np.sin(dec)], axis=-1)


def _chord(arcsec):
    return 2.0 * np.sin(np.radians(np.asarray(arcsec, dtype=float) / 3600.0) / 2.0)


_MERGE_FIELDS = ("diameter", "minor_arcmin", "pa_deg", "redshift", "parallax_mas", "Bmag", "Vmag",
                 "spectral_type", "absolute_mag", "common_name", "mag", "Teff", "bp_rp", "bv",
                 "planets", "xray_flux")


def merge_hits(hits: list) -> list:
    """One row per object.

    Two hits are the same object when they share an identifier (OpenNGC's
    cross-IDs, HyperLEDA's alternate names, Magakian's vdB / Ced numbers, NED
    and SIMBAD main IDs, ...) and lie within a few arcminutes, or when their
    positions agree within what both catalogs' positions allow (pos_err, plus a
    tenth of the size for two extended objects of one kind) and their kinds are
    compatible: a foreground star never swallows the galaxy behind it, while an
    X-ray or radio source (kind 'any') joins the object it sits on.

    Catalogs are taken one at a time, best first (SIMBAD, OpenNGC, ...): the
    first gives a row its name and values, later ones fill what it lacks and
    add their names to aliases / catalogs. A catalog never lists one object
    twice, so a catalog's hits are matched only against the rows of the
    catalogs before it -- one KD-tree per catalog instead of a search per
    pair (11,400 hits: 53 s per pair, a fraction of a second this way).
    """
    if not hits:
        return []
    from scipy.spatial import cKDTree
    batches: dict = {}
    for h in hits:
        try:
            float(h["ra"]), float(h["dec"])
        except Exception:
            continue
        batches.setdefault(h.get("source_key") or h.get("catalog", ""), []).append(h)
    order = sorted(batches.values(), key=lambda b: min(x.get("priority", 50) for x in b))

    objs: list = []
    oxyz = np.zeros((0, 3))
    keys_to_obj: dict = {}
    for batch in order:
        tree = cKDTree(oxyz) if len(objs) else None
        bxyz = _xyz([h["ra"] for h in batch], [h["dec"] for h in batch])
        reach = np.array([max(float(h.get("pos_err", 2.0)), 2.0) for h in batch])
        if tree is not None:
            cands = tree.query_ball_point(bxyz, r=_chord(np.maximum(reach, 150.0)))
        else:
            cands = [[] for _ in batch]
        new_xyz = []
        for h, x, rch, cand in zip(batch, bxyz, reach, cands):
            ra, dec = float(h["ra"]), float(h["dec"])
            hk = _keys_of(h)
            hcls = match_class(h.get("short_type", ""))
            hsize = h.get("diameter") if isinstance(h.get("diameter"), (int, float)) else None
            target = None
            # 1) a shared identifier, close enough to be the same thing
            for k in hk:
                j = keys_to_obj.get(k)
                if j is None:
                    continue
                o = objs[j]
                lim = max(180.0, 60.0 * max(hsize or 0.0, o.get("_size") or 0.0))
                if float(sep_arcsec(ra, dec, o["ra"], o["dec"])) <= lim:
                    target = j
                    break
            # 2) position + kind
            if target is None and cand:
                J = np.asarray(cand, dtype=int)
                d = np.degrees(np.arccos(np.clip(oxyz[J] @ x, -1.0, 1.0))) * 3600.0
                best_d = None
                for j, dj in zip(J, d):
                    o = objs[j]
                    if not _compatible(hcls, o["_cls"]):
                        continue
                    tol = max(rch, o["_err"])
                    osz = o.get("_size")
                    if (hsize and osz and hcls == o["_cls"]
                            and hcls in ("galaxy", "group", "cluster", "nebula")):
                        tol = max(tol, min(120.0, 6.0 * min(hsize, osz)))
                    if dj <= tol and (best_d is None or dj < best_d):
                        target, best_d = int(j), dj
            if target is None:
                o = dict(h)
                o["catalogs"] = [h.get("catalog", "")]
                o["aliases"] = list(h.get("aliases") or [])
                o["_cls"] = hcls
                o["_err"] = max(float(h.get("pos_err", 2.0)), 1.0)
                o["_size"] = hsize
                objs.append(o)
                new_xyz.append(x)
                j = len(objs) - 1
                for k in hk:
                    keys_to_obj.setdefault(k, j)
                continue
            o = objs[target]
            cat = h.get("catalog", "")
            if cat and cat not in o["catalogs"]:
                o["catalogs"].append(cat)
            for n in [h.get("name", "")] + list(h.get("aliases") or []):
                n = clean_name(n)
                if n and n != o["name"] and n not in o["aliases"]:
                    o["aliases"].append(n)
            for k in hk:
                keys_to_obj.setdefault(k, target)
            for f in _MERGE_FIELDS:
                if f in h:
                    o[f] = _better(o.get(f), h.get(f))
            if o.get("diameter_display") in (None, NA, "") and h.get("diameter_display") not in (None, NA, ""):
                o["diameter_display"] = h["diameter_display"]
            if not o.get("mag_display") and h.get("mag_display"):
                o["mag_display"] = h["mag_display"]
                o["mag_band"] = h.get("mag_band")
            if o.get("distance_ly") in (None, NA) and h.get("distance_ly") not in (None, NA):
                o["distance_ly"] = h["distance_ly"]
                o["comoving_distance"] = h.get("comoving_distance", NA)
            # a definite kind beats a detection: NED's "UV source" is a TIC star
            if (o["_cls"] == "any" and hcls != "any") or (
                    o["short_type"] in ("?", "", None) and h.get("short_type") not in ("?", "", None)):
                o["short_type"] = h.get("short_type")
                o["long_type"] = h.get("long_type", "")
                o["_cls"] = hcls
            if o.get("_size") is None and hsize:
                o["_size"] = hsize
        if new_xyz:
            oxyz = np.vstack([oxyz, np.asarray(new_xyz)])
    for o in objs:
        for k in ("_cls", "_err", "_size"):
            o.pop(k, None)
    _unique_names(objs)
    return objs


def _unique_names(rows):
    """Every row needs a unique name: the table, the overlay highlight and the
    click handlers find an object by it."""
    seen = {}
    for r in rows:
        n = r.get("name") or ""
        if not n:
            n = r["name"] = f"J{r['ra']:.5f}{r['dec']:+.5f}"
        k = seen.get(n, 0) + 1
        seen[n] = k
        if k > 1:
            r["name"] = f"{n} #{k}"
