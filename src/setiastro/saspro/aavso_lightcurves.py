# src/setiastro/saspro/aavso_lightcurves.py
# Copyright (c) Franklin Marek / SetiAstro (www.setiastro.com). GPLv3.
"""
AAVSO Light Curves: plot and period-search magnitude time series without
measuring a single frame.

Variable Stars & Exoplanets measures frames; this window starts from the
measurements.  Each night is processed once and exported to AAVSO, and any
number of those files, or the AAVSO International Database itself, are
combined here.  That is how Peranso is used: thousands of subs are never
measured twice to see one more night next to the others.

Sources
  * AAVSO Extended and Visual Format files: Export -> AAVSO's output, or
    anyone's WebObs submission;
  * the CSV the AAVSO website's data download produces, and this window's
    own Save Data (the same columns);
  * the AAVSO International Database by star name, through the VSX API
    (view=api.delim, no login).  The star's VSX record (view=api.object)
    supplies its position, type, period and epoch.

Times become BJD_TDB once the star's position is known (VSX, or the #RA/#DEC
lines Export -> AAVSO writes), so JD and HJD rows share one time standard:
HJD - JD reaches 8.3 minutes, a sizeable phase error for a 3-hour period.

Fainter-than estimates (limits, not measurements) and AAVSO observations that
failed validation (flag T) are left out.  The period search removes each
series' own median first, because two observers or two bands of one star sit
at different zero points.

Everything above the Qt section is Qt-free: parse, fetch, convert, search.
"""
from __future__ import annotations

import csv
import math
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Callable, Optional

import numpy as np
import pandas as pd

from PyQt6.QtCore import QCoreApplication, QDate, QSettings, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDateEdit, QDialog, QDoubleSpinBox,
    QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel,
    QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QProgressBar,
    QPushButton, QSplitter, QTabWidget, QTreeWidget, QTreeWidgetItem,
    QVBoxLayout, QWidget,
)


def _tr(text: str) -> str:
    return QCoreApplication.translate("AAVSOLightCurves", text)


VSX_URL = "https://aavso.org/vsx/index.php"
_HEADERS = {"User-Agent": "SetiAstroSuitePro (AAVSO light curves)"}
AAVSO_CREDIT = ("We acknowledge with thanks the variable star observations from the "
                "AAVSO International Database contributed by observers worldwide "
                "and used in this research.")

COLUMNS = ("star", "skey", "t_raw", "tsys", "mag", "err", "band", "obs",
           "mtype", "val", "source")
NIGHT_GAP_D = 0.3          # a gap this long (7.2 h) starts a new observing night
MAX_ERRORBAR_POINTS = 20000  # above this a series is drawn without error bars


class Cancelled(Exception):
    """The user stopped a download."""


class ParseError(ValueError):
    """The file is not one of the formats this window reads."""


# ═══════════════════════════════ small helpers ══════════════════════════════

def star_key(name) -> str:
    """One key for the spellings of one star: 'V0336 APS', 'V336 Aps' and
    'V* V336 Aps' all give 'V336 APS'."""
    s = " ".join(str(name or "").split()).upper()
    s = re.sub(r"^(V\*|\*\*?)\s+", "", s)          # SIMBAD object-type tag
    s = re.sub(r"^V0+(\d)", r"V\1", s)             # VSX pads V-numbers
    return s


def _num(s) -> float:
    try:
        v = float(str(s).strip())
    except (TypeError, ValueError):
        return math.nan
    return v if math.isfinite(v) else math.nan


def _band(b) -> str:
    b = str(b or "").strip()
    if not b:
        return "?"
    return "Vis." if b.lower().startswith("vis") else b.upper()


def _excel_jd(s: str) -> float:
    """AAVSO's EXCEL date ('12/31/2007 12:59:59 a.m.', UT) -> JD."""
    txt = (str(s).replace("a.m.", "AM").replace("p.m.", "PM")
           .replace("A.M.", "AM").replace("P.M.", "PM"))
    for fmt in ("%m/%d/%Y %I:%M:%S %p", "%m/%d/%Y %H:%M:%S", "%m/%d/%Y %I:%M %p", "%m/%d/%Y %H:%M"):
        try:
            d = datetime.strptime(txt.strip(), fmt)
        except ValueError:
            continue
        return jd_from_datetime(d)
    return math.nan


def jd_from_datetime(d: datetime) -> float:
    """JD of a naive UTC datetime (no astropy, no leap-second table)."""
    return 2440587.5 + (d - datetime(1970, 1, 1)).total_seconds() / 86400.0


def iso_date(jd: float) -> str:
    try:
        return (datetime(1970, 1, 1) + timedelta(days=float(jd) - 2440587.5)).strftime("%Y-%m-%d")
    except (OverflowError, ValueError):
        return ""


def _empty_frame() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype=("float64" if c in ("t_raw", "mag", "err") else "object"))
                         for c in COLUMNS})


def _frame(rows, source: str) -> pd.DataFrame:
    """rows: (star, t_raw, tsys, mag, err, band, obs, mtype, val)."""
    if not rows:
        return _empty_frame()
    df = pd.DataFrame(rows, columns=("star", "t_raw", "tsys", "mag", "err", "band", "obs",
                                     "mtype", "val"))
    df["skey"] = [star_key(s) for s in df["star"]]
    df["source"] = source
    df["t_raw"] = df["t_raw"].astype("float64")
    df["mag"] = df["mag"].astype("float64")
    df["err"] = df["err"].astype("float64")
    return df[list(COLUMNS)]


# ═══════════════════════════════ file parsing ═══════════════════════════════

def _resolve_delim(v: str) -> Optional[str]:
    w = str(v or "").strip()
    lw = w.lower()
    words = {"tab": "\t", "\\t": "\t", "comma": ",", "semicolon": ";", "semi-colon": ";",
             "pipe": "|", "exclamation": "!", "exclamation point": "!"}
    if lw in words:
        return words[lw]
    return w[:1] if w else None


def _sniff_delim(lines) -> str:
    best, score = ",", -1
    for d in (",", ";", "|", "\t", "!"):
        n = [ln.count(d) for ln in lines if ln.strip()]
        if n and min(n) >= 2 and min(n) > score:
            best, score = d, min(n)
    return best


def _parse_upload(lines, heads: dict, typ: str, source: str):
    """AAVSO Extended / Visual Format (a WebObs upload file)."""
    data = [ln for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]
    delim = _resolve_delim(heads.get("DELIM", "")) or _sniff_delim(data[:20])
    date_kind = heads.get("DATE", "JD").strip().upper()
    tsys = "HJD" if date_kind == "HJD" else ("BJD" if date_kind.startswith("BJD") else "JD")
    obs = heads.get("OBSCODE", "").strip().upper() or "?"
    visual = typ == "VISUAL"
    rows, bad, limits = [], 0, 0
    for ln in data:
        f = [x.strip() for x in ln.split(delim)]
        if len(f) < (3 if visual else 5):
            bad += 1
            continue
        mag_txt = f[2]
        if mag_txt.startswith("<"):
            limits += 1
            continue
        t = _excel_jd(f[1]) if date_kind == "EXCEL" else _num(f[1])
        m = _num(mag_txt)
        if not (math.isfinite(t) and math.isfinite(m)):
            bad += 1
            continue
        if visual:
            err, band, mtype = math.nan, "Vis.", ""
        else:
            err = _num(f[3])
            band = _band(f[4])
            mtype = f[6].upper() if len(f) > 6 else ""
        rows.append((f[0], t, tsys, m, err, band, obs, mtype, ""))
    meta = {"ra": heads.get("RA", ""), "dec": heads.get("DEC", ""), "obscode": obs,
            "software": heads.get("SOFTWARE", ""), "bad": bad, "limits": limits,
            "failed": 0, "tsys": tsys}
    return _frame(rows, source), meta


# Column names in the AAVSO website's CSV download / VSX api.delim output.
_TABLE_COLS = {
    "jd": ("jd",), "hjd": ("hjd",), "bjd": ("bjd", "bjd_tdb"),
    "mag": ("magnitude", "mag"), "err": ("uncertainty", "uncert", "merr"),
    "band": ("band", "filt", "filter"), "obs": ("observer code", "by", "obscode"),
    "star": ("star name", "starname", "name"), "mtype": ("measurement method", "mtype"),
    "val": ("validation flag", "val"), "fainter": ("fainterthan",),
}


def _parse_table(header, records, source: str, default_star: str = ""):
    """Header row + records (lists of strings): the website CSV or api.delim."""
    low = [h.strip().lower() for h in header]
    col = {}
    for key, names in _TABLE_COLS.items():
        for nm in names:
            if nm in low:
                col[key] = low.index(nm)
                break
    if "mag" not in col or not ({"jd", "hjd", "bjd"} & set(col)):
        raise ParseError(_tr("no JD and magnitude columns"))

    def get(f, key):
        i = col.get(key)
        return f[i].strip() if i is not None and i < len(f) else ""

    rows, bad, limits, failed = [], 0, 0, 0
    for f in records:
        if not f or not any(x.strip() for x in f):
            continue
        mag_txt = get(f, "mag")
        if mag_txt.startswith("<") or get(f, "fainter") == "1":
            limits += 1
            continue
        if get(f, "val").upper() == "T":          # failed AAVSO validation
            failed += 1
            continue
        t, tsys = math.nan, "JD"
        for key, ts in (("jd", "JD"), ("hjd", "HJD"), ("bjd", "BJD")):
            v = _num(get(f, key))
            if math.isfinite(v):
                t, tsys = v, ts
                break
        m = _num(mag_txt)
        if not (math.isfinite(t) and math.isfinite(m)):
            bad += 1
            continue
        rows.append((get(f, "star") or default_star, t, tsys, m, _num(get(f, "err")),
                     _band(get(f, "band")), get(f, "obs").upper() or "?",
                     get(f, "mtype").upper(), get(f, "val").upper()))
    meta = {"ra": "", "dec": "", "obscode": "", "software": "", "bad": bad,
            "limits": limits, "failed": failed, "tsys": "JD"}
    return _frame(rows, source), meta


def parse_text(text: str, source: str):
    """Any supported format, from its text.  (DataFrame, meta)."""
    lines = text.splitlines()
    first = next((ln for ln in lines if ln.strip()), "")
    if "@@@" in first:
        return _parse_table(first.split("@@@"),
                            (ln.split("@@@") for ln in lines[lines.index(first) + 1:]), source)
    heads = {}
    for ln in lines:
        s = ln.strip()
        if s.startswith("#") and "=" in s:
            k, v = s[1:].split("=", 1)
            heads.setdefault(k.strip().upper(), v.strip())
    typ = heads.get("TYPE", "").strip().upper()
    if typ in ("EXTENDED", "VISUAL"):
        return _parse_upload(lines, heads, typ, source)
    if typ == "EXOPLANET":
        raise ParseError(_tr("an AAVSO Exoplanet report (relative flux, not magnitudes)"))
    low = first.lower()
    if "jd" in low and "mag" in low:
        rd = csv.reader(lines[lines.index(first):])
        header = next(rd)
        return _parse_table(header, rd, source)
    raise ParseError(_tr("not an AAVSO Extended, Visual or data-download file"))


def parse_file(path: str):
    with open(path, "rb") as fh:
        raw = fh.read()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    return parse_text(text, os.path.basename(path))


def write_csv(df: pd.DataFrame, path: str):
    """The AAVSO website-download columns, so parse_file reads it back.  JD,
    HJD or BJD is filled per row as the row was recorded."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["JD", "HJD", "BJD", "Magnitude", "Uncertainty", "Band", "Observer Code",
                    "Star Name", "Measurement Method", "Validation Flag", "Source"])
        for r in df.itertuples(index=False):
            t = f"{r.t_raw:.6f}"
            w.writerow([t if r.tsys == "JD" else "", t if r.tsys == "HJD" else "",
                        t if r.tsys == "BJD" else "", f"{r.mag:.4f}",
                        f"{r.err:.4f}" if math.isfinite(r.err) else "", r.band, r.obs,
                        r.star, r.mtype, r.val, r.source])


def radec_from_header(ra_txt: str, dec_txt: str):
    """'#RA=14:15:02.95' / '#DEC=-74:14:47.6' (or decimal degrees) -> degrees."""
    if not ra_txt or not dec_txt:
        return None
    try:
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        if ":" in ra_txt or " " in ra_txt.strip():
            c = SkyCoord(ra_txt, dec_txt, unit=(u.hourangle, u.deg))
        else:
            c = SkyCoord(float(ra_txt) * u.deg, float(dec_txt) * u.deg)
        return float(c.ra.deg), float(c.dec.deg)
    except Exception:
        return None


# ═══════════════════════════════ AAVSO / VSX ════════════════════════════════

def fetch_vsx_object(ident: str, timeout: float = 15.0) -> Optional[dict]:
    """The star's VSX record, or None when VSX doesn't know the name."""
    import requests
    r = requests.get(VSX_URL, params={"view": "api.object", "ident": ident, "format": "json"},
                     headers=_HEADERS, timeout=timeout)
    r.raise_for_status()
    o = r.json().get("VSXObject")
    if not isinstance(o, dict) or not o:
        return None
    return {"name": str(o.get("Name") or ident), "auid": str(o.get("AUID") or ""),
            "ra": _num(o.get("RA2000")), "dec": _num(o.get("Declination2000")),
            "type": str(o.get("VariabilityType") or ""), "period": _num(o.get("Period")),
            "epoch": _num(o.get("Epoch")),
            "range": " – ".join(x for x in (str(o.get("MaxMag") or ""), str(o.get("MinMag") or "")) if x)}


def fetch_observations(ident: str, fromjd: Optional[float] = None, tojd: Optional[float] = None, *,
                       progress: Optional[Callable[[int], None]] = None,
                       cancelled: Optional[Callable[[], bool]] = None, timeout: float = 90.0):
    """AAVSO International Database observations of one star.  (DataFrame, meta)."""
    import requests
    params = {"view": "api.delim", "ident": ident, "delimiter": "@@@"}
    if fromjd is not None:
        params["fromjd"] = f"{fromjd:.5f}"
    if tojd is not None:
        params["tojd"] = f"{tojd:.5f}"
    chunks, n = [], 0
    with requests.get(VSX_URL, params=params, headers=_HEADERS, timeout=(20, timeout),
                      stream=True) as r:
        r.raise_for_status()
        for c in r.iter_content(chunk_size=1 << 18):
            if cancelled is not None and cancelled():
                raise Cancelled()
            chunks.append(c)
            n += len(c)
            if progress is not None:
                progress(n)
    text = b"".join(chunks).decode("utf-8", errors="replace")
    del chunks
    first = text[:400].splitlines()[0] if text else ""
    if "@@@" not in first:
        raise IOError(_tr("AAVSO returned an unexpected response"))
    return parse_text(text, "AAVSO")


# ═══════════════════════════════ time ═══════════════════════════════════════

def to_bjd_tdb(t_raw, tsys, ra_deg: float, dec_deg: float) -> np.ndarray:
    """JD (UTC) and HJD rows -> BJD_TDB for a star at (ra, dec); BJD rows as
    they are.  Geocentric: the observer's position moves it by <= 21 ms."""
    from setiastro.saspro import exoplanet_transit as xfit
    t = np.asarray(t_raw, dtype=np.float64)
    ts = np.asarray(tsys, dtype=object)
    out = t.copy()
    jd_m = ts == "JD"
    if np.any(jd_m):
        out[jd_m] = xfit.bjd_tdb(t[jd_m], ra_deg, dec_deg, None)
    hjd_m = ts == "HJD"
    if np.any(hjd_m):
        out[hjd_m] = xfit.bjd_tdb(t[hjd_m] - _helio_ltt_days(t[hjd_m], ra_deg, dec_deg),
                                  ra_deg, dec_deg, None)
    return out


def _helio_ltt_days(jd, ra_deg, dec_deg) -> np.ndarray:
    """Heliocentric light-time correction (HJD - JD), in days.  Evaluated at
    the HJD itself: over 8 minutes it changes by microseconds."""
    import warnings
    from astropy.time import Time
    from astropy.coordinates import EarthLocation, SkyCoord
    import astropy.units as u
    from setiastro.saspro import exoplanet_transit as xfit
    target = SkyCoord(ra=float(ra_deg) * u.deg, dec=float(dec_deg) * u.deg, frame="icrs")
    geocentre = EarthLocation.from_geocentric(0.0, 0.0, 0.0, unit=u.m)
    with xfit._iers_offline(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = Time(np.asarray(jd, dtype=np.float64), format="jd", scale="utc", location=geocentre)
        ltt = t.light_travel_time(target, kind="heliocentric", ephemeris="builtin")
    return np.asarray(ltt.to_value(u.day), dtype=np.float64)


def night_groups(t, gap: float = NIGHT_GAP_D) -> np.ndarray:
    """Observing night of every point: a new night after a gap longer than `gap` days."""
    t = np.asarray(t, dtype=np.float64)
    if t.size == 0:
        return np.zeros(0, dtype=int)
    o = np.argsort(t, kind="stable")
    brk = np.concatenate(([0], np.cumsum(np.diff(t[o]) > gap)))
    g = np.empty(t.size, dtype=int)
    g[o] = brk
    return g


# ═══════════════════════════════ period search ══════════════════════════════

def center_series(y, groups) -> np.ndarray:
    """Each series minus its own median: observers and bands have their own zero points."""
    y = np.asarray(y, dtype=np.float64)
    out = y.copy()
    g = np.asarray(groups)
    for k in np.unique(g):
        m = g == k
        out[m] = y[m] - np.nanmedian(y[m])
    return out


@dataclass
class PeriodResult:
    freq: np.ndarray
    power: np.ndarray
    peaks: list = field(default_factory=list)       # [(period_d, power)], best first
    n_points: int = 0
    baseline: float = 0.0
    pmin: float = 0.0
    pmax: float = 0.0
    coarse: bool = False                            # grid capped below 10x oversampling


def period_search(t, y, dy, groups, pmin: float, pmax: float, *, oversample: int = 10,
                  max_freqs: int = 3_000_000, n_peaks: int = 8) -> PeriodResult:
    """Lomb-Scargle over periods pmin..pmax (days), each series centred first.
    `pmax` is held to the baseline: a longer period isn't covered once."""
    from astropy.timeseries import LombScargle
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    g = np.asarray(groups)
    ok = np.isfinite(t) & np.isfinite(y)
    t, y, g = t[ok], y[ok], g[ok]
    e = None
    if dy is not None:
        e = np.asarray(dy, dtype=np.float64)[ok]
        good = np.isfinite(e) & (e > 0)
        if np.count_nonzero(good) < 0.5 * e.size:
            e = None
        else:
            # Missing errors take the median; a floor keeps a few tiny
            # quoted errors from outweighing everyone else.
            e = np.where(good, np.maximum(e, 0.002), float(np.median(e[good])))
    if t.size < 10:
        raise ValueError(_tr("Too few points for a period search (need at least 10)."))
    baseline = float(t.max() - t.min())
    if baseline <= 0:
        raise ValueError(_tr("All points have the same time."))
    pmax = min(float(pmax), baseline)
    pmin = float(pmin)
    if not (0 < pmin < pmax):
        raise ValueError(_tr("The minimum period must be positive and below the maximum "
                             "(the maximum is held to the {0:.3g}-day span of the data).").format(baseline))
    fmin, fmax = 1.0 / pmax, 1.0 / pmin
    df = 1.0 / (oversample * baseline)
    n_f = int(math.ceil((fmax - fmin) / df)) + 1
    coarse = n_f > max_freqs
    n_f = min(n_f, max_freqs)
    freq = np.linspace(fmin, fmax, n_f)
    yc = center_series(y, g)
    ls = LombScargle(t - t.min(), yc, e)
    method = "fast" if n_f * t.size > 2e7 else "auto"
    power = np.asarray(ls.power(freq, method=method, assume_regular_frequency=True),
                       dtype=np.float64)
    power = np.where(np.isfinite(power), power, 0.0)

    peaks = []
    if power.size >= 3:
        loc = np.flatnonzero((power[1:-1] >= power[:-2]) & (power[1:-1] >= power[2:])) + 1
        loc = loc[np.argsort(power[loc])[::-1]]
        sep = 1.0 / baseline            # side lobes of one peak sit 1/baseline apart
        chosen = []
        for i in loc:
            if all(abs(freq[i] - freq[j]) > sep for j in chosen):
                chosen.append(i)
                if len(chosen) >= n_peaks:
                    break
        peaks = [(1.0 / float(freq[i]), float(power[i])) for i in chosen]
    return PeriodResult(freq=freq, power=power, peaks=peaks, n_points=int(t.size),
                        baseline=baseline, pmin=pmin, pmax=pmax, coarse=coarse)


def phase_of(t, period: float, epoch: float) -> np.ndarray:
    """Phase in [-0.5, 0.5): 0 at the epoch."""
    ph = np.mod((np.asarray(t, dtype=np.float64) - epoch) / period + 0.5, 1.0) - 0.5
    return ph


def extreme_light_epoch(t, y, period: float, which: str = "min", bins: int = 50) -> float:
    """Epoch of minimum (largest magnitude) or maximum light, from the fold
    binned into `bins` and smoothed over three bins."""
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(t) & np.isfinite(y)
    t, y = t[ok], y[ok]
    if t.size < 3 or not (period > 0):
        return float(t.min()) if t.size else 0.0
    t0 = float(t.min())
    ph = np.mod((t - t0) / period, 1.0)
    k = np.minimum((ph * bins).astype(int), bins - 1)
    cnt = np.bincount(k, minlength=bins).astype(np.float64)
    s = np.bincount(k, weights=y, minlength=bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s / cnt
    filled = np.where(np.isfinite(mean), mean, np.nanmean(mean))
    smooth = (np.roll(filled, 1) + filled + np.roll(filled, -1)) / 3.0
    smooth = np.where(cnt > 0, smooth, np.nan)
    j = int(np.nanargmax(smooth) if which == "min" else np.nanargmin(smooth))
    return t0 + (j + 0.5) / bins * period


# ═══════════════════════════════ jobs (worker thread) ═══════════════════════

def load_files_job(paths, stars: dict, *, progress, cancelled):
    """Parse files, look the stars up in VSX, convert times.  Runs off the GUI thread."""
    frames, errors, metas = [], [], []
    for i, p in enumerate(paths):
        if cancelled():
            raise Cancelled()
        progress(i, len(paths), os.path.basename(p))
        try:
            df, meta = parse_file(p)
        except Exception as e:
            errors.append((p, str(e)))
            continue
        if df.empty:
            errors.append((p, _tr("no usable observations")))
            continue
        meta["skeys"] = sorted(set(df["skey"]))
        frames.append(df)
        metas.append(meta)
    df = pd.concat(frames, ignore_index=True) if frames else _empty_frame()
    header_pos = {}
    for m in metas:
        rd = radec_from_header(m.get("ra", ""), m.get("dec", ""))
        if rd is not None and len(m["skeys"]) == 1:
            header_pos.setdefault(m["skeys"][0], rd)
    new = resolve_stars(df, stars, header_pos, progress=progress, cancelled=cancelled)
    return {"df": df, "stars": new, "errors": errors, "metas": metas, "n_files": len(paths)}


def download_job(ident, fromjd, tojd, stars: dict, *, progress, cancelled):
    progress(0, 0, _tr("Looking up {0} in VSX…").format(ident))
    vsx = fetch_vsx_object(ident)
    if vsx is None:
        raise LookupError(_tr("VSX has no star called “{0}”.").format(ident))
    df, meta = fetch_observations(vsx["auid"] or vsx["name"], fromjd, tojd,
                                  progress=lambda n: progress(n, 0, "bytes"),
                                  cancelled=cancelled)
    df["star"] = vsx["name"]
    df["skey"] = star_key(vsx["name"])
    info = {"name": vsx["name"], "ra": vsx["ra"], "dec": vsx["dec"], "vsx": vsx,
            "aliases": {star_key(ident), star_key(vsx["auid"]), star_key(vsx["name"])}}
    new = resolve_stars(df, {**stars, star_key(vsx["name"]): info}, {}, progress=progress,
                        cancelled=cancelled)
    new[star_key(vsx["name"])] = info
    return {"df": df, "stars": new, "meta": meta, "vsx": vsx, "ident": ident}


def resolve_stars(df: pd.DataFrame, stars: dict, header_pos: dict, *, progress, cancelled) -> dict:
    """Name -> VSX record and position for every star in `df` not yet known,
    then df['t'] / df['tkind'] (BJD_TDB where the position is known).  VSX
    aliases (AUID, padded V-number) fold onto the VSX name."""
    out = {}
    offline = False
    for skey in sorted(set(df["skey"])):
        if cancelled():
            raise Cancelled()
        info = stars.get(skey)
        if info is None:
            for k, v in stars.items():
                if skey in v.get("aliases", ()):
                    info = v
                    break
        if info is None:
            name = str(df.loc[df["skey"] == skey, "star"].iloc[0])
            vsx = None
            if not offline:
                progress(0, 0, _tr("Looking up {0} in VSX…").format(name))
                try:
                    vsx = fetch_vsx_object(name, timeout=10.0)
                except Exception:
                    offline = True          # one failure: don't wait on every star
            rd = header_pos.get(skey)
            if vsx is not None and math.isfinite(vsx["ra"]) and math.isfinite(vsx["dec"]):
                rd = (vsx["ra"], vsx["dec"])
            info = {"name": vsx["name"] if vsx else name,
                    "ra": rd[0] if rd else math.nan, "dec": rd[1] if rd else math.nan,
                    "vsx": vsx,
                    "aliases": {skey} | ({star_key(vsx["auid"]), star_key(vsx["name"])} if vsx else set())}
        out[skey] = info
    canon = {k: star_key(v["name"]) for k, v in out.items()}
    result = {canon[k]: v for k, v in out.items()}
    if len(df):
        df["skey"] = [canon.get(k, k) for k in df["skey"]]
        names = {canon[k]: v["name"] for k, v in out.items()}
        df["star"] = [names.get(k, s) for k, s in zip(df["skey"], df["star"])]
        t = df["t_raw"].to_numpy(dtype=np.float64).copy()
        kind = df["tsys"].to_numpy(dtype=object).copy()
        for k in set(df["skey"]):
            info = result.get(k) or stars.get(k)
            if not info or not (math.isfinite(info.get("ra", math.nan))
                                and math.isfinite(info.get("dec", math.nan))):
                continue
            m = (df["skey"] == k).to_numpy()
            progress(0, 0, _tr("Converting times to BJD_TDB…"))
            try:
                t[m] = to_bjd_tdb(t[m], kind[m], info["ra"], info["dec"])
                kind[m] = "BJD_TDB"
            except Exception as e:
                print(f"[AAVSO LC] BJD conversion failed for {k}: {e}")
        df["t"] = t
        df["tkind"] = kind
    return result


# ═══════════════════════════════ Qt ═════════════════════════════════════════

_LIVE_JOBS: set = set()      # running jobs outlive a closed window until they finish


class _Job(QThread):
    progressed = pyqtSignal(int, int, str)
    succeeded = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, fn, *args):
        super().__init__(None)              # parent=None: SASpro's QThread rule
        self._fn, self._args = fn, args
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            out = self._fn(*self._args,
                           progress=lambda d, t=0, s="": self.progressed.emit(int(d), int(t), str(s)),
                           cancelled=lambda: self._cancel)
        except Cancelled:
            self.failed.emit("")
        except Exception as e:
            self.failed.emit(str(e) or type(e).__name__)
        else:
            self.succeeded.emit(out)


def _reap(job):
    job.wait()                  # returns at once: finished has been emitted
    _LIVE_JOBS.discard(job)


class _PeriodJob(QThread):
    succeeded = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, args, kwargs):
        super().__init__(None)
        self._a, self._k = args, kwargs

    def run(self):
        try:
            self.succeeded.emit(period_search(*self._a, **self._k))
        except Exception as e:
            self.failed.emit(str(e) or type(e).__name__)


_BIN_CHOICES = (0, 2, 5, 10, 15, 30, 60)


class AAVSOLightCurvesDialog(QDialog):
    """Saved AAVSO files and AAVSO database downloads: light curve,
    Lomb-Scargle periodogram and phase fold, with no frames involved."""

    def __init__(self, parent=None, ident: str = ""):
        super().__init__(parent)
        self.setWindowTitle(self.tr("AAVSO Light Curves"))
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self.setWindowFlag(Qt.WindowType.WindowMinimizeButtonHint, True)
        self.resize(1280, 800)
        self._df = _empty_frame()
        self._df["t"] = pd.Series(dtype="float64")
        self._df["tkind"] = pd.Series(dtype="object")
        self._stars: dict = {}
        self._period_result: Optional[PeriodResult] = None
        self._pg_cache = None
        self._jobs: list = []
        self._closed = False
        self._redraw_timer = QTimer(self)
        self._redraw_timer.setSingleShot(True)
        self._redraw_timer.setInterval(120)
        self._redraw_timer.timeout.connect(self._redraw)
        self._fold_timer = QTimer(self)
        self._fold_timer.setSingleShot(True)
        self._fold_timer.setInterval(150)
        self._fold_timer.timeout.connect(self._on_period_settled)

        from setiastro.saspro.exoplanet_sciplot import SciPlotWidget
        from setiastro.saspro.widgets.factory_reset import make_reset_button, snapshot_controls

        # ── Data ──
        data_box = QGroupBox(self.tr("Data"))
        D = QVBoxLayout(data_box)
        r = QHBoxLayout()
        self.open_btn = QPushButton(self.tr("Open AAVSO Files…"))
        self.open_btn.setToolTip(self.tr(
            "AAVSO Extended or Visual Format files (what Export → AAVSO writes,\n"
            "or any WebObs submission), the CSV from the AAVSO website's data\n"
            "download, or a file saved here.  Pick several at once; opening\n"
            "more adds to what is loaded."))
        self.open_btn.clicked.connect(self.open_files)
        self.clear_btn = QPushButton(self.tr("Clear"))
        self.clear_btn.setToolTip(self.tr(
            "Remove everything loaded in this window. Files on disk are not touched."))
        self.clear_btn.clicked.connect(self.clear_data)
        r.addWidget(self.open_btn, 1)
        r.addWidget(self.clear_btn)
        D.addLayout(r)

        form = QFormLayout()
        form.setContentsMargins(0, 4, 0, 0)
        self.ident_edit = QLineEdit(ident)
        self.ident_edit.setPlaceholderText(self.tr("e.g. V336 Aps, SS Cyg, 000-BQM-244"))
        self.ident_edit.returnPressed.connect(self.download)
        form.addRow(self.tr("Star:"), self.ident_edit)
        tip = self.tr("The star to download, by its name or AAVSO identifier "
                      "(AUID). Press Enter to download it.")
        self.ident_edit.setToolTip(tip)
        if form.labelForField(self.ident_edit) is not None:
            form.labelForField(self.ident_edit).setToolTip(tip)
        dr = QHBoxLayout()
        today = QDate.currentDate()
        self.from_date = QDateEdit(today.addDays(-90))
        self.to_date = QDateEdit(today)
        for de in (self.from_date, self.to_date):
            de.setCalendarPopup(True)
            de.setDisplayFormat("yyyy-MM-dd")
        self.all_dates_chk = QCheckBox(self.tr("All"))
        self.all_dates_chk.setToolTip(self.tr(
            "Every observation AAVSO holds.  A well-observed star has hundreds\n"
            "of thousands (SS Cyg: ~110 MB for 2009–2026)."))
        self.all_dates_chk.toggled.connect(lambda on: (self.from_date.setEnabled(not on),
                                                       self.to_date.setEnabled(not on)))
        dr.addWidget(self.from_date, 1)
        dr.addWidget(QLabel("–"))
        dr.addWidget(self.to_date, 1)
        dr.addWidget(self.all_dates_chk)
        form.addRow(self.tr("Dates:"), dr)
        tip = self.tr("Date range to download, both days included. "
                      "Ignored when All is ticked.")
        for w in (self.from_date, self.to_date, form.labelForField(dr)):
            if w is not None:
                w.setToolTip(tip)
        D.addLayout(form)
        self.download_btn = QPushButton(self.tr("Download from AAVSO"))
        self.download_btn.setToolTip(self.tr(
            "Observations of the star from the AAVSO International Database\n"
            "(VSX API, no login), added to what is loaded.  Your own\n"
            "submissions are there too.  When you publish AAVSO data, AAVSO\n"
            "asks for this acknowledgment:\n\n{0}").format(AAVSO_CREDIT))
        self.download_btn.clicked.connect(self.download)
        D.addWidget(self.download_btn)

        self.series_tree = QTreeWidget()
        self.series_tree.setHeaderLabels([self.tr("Series"), self.tr("Points"), self.tr("Nights")])
        self.series_tree.setRootIsDecorated(False)
        self.series_tree.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.series_tree.setToolTip(self.tr(
            "One row per observer and band (and star).  Checked series are\n"
            "plotted and used by the period search; the plots show up to 8."))
        hdr = self.series_tree.header()
        hdr.setStretchLastSection(False)
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.series_tree.itemChanged.connect(self._on_series_toggled)
        D.addWidget(self.series_tree, 1)
        r = QHBoxLayout()
        self.check_all_btn = QPushButton(self.tr("Check All"))
        self.check_none_btn = QPushButton(self.tr("Uncheck All"))
        self.check_all_btn.clicked.connect(lambda: self._check_all(True))
        self.check_none_btn.clicked.connect(lambda: self._check_all(False))
        r.addWidget(self.check_all_btn)
        r.addWidget(self.check_none_btn)
        D.addLayout(r)

        # ── Plot ──
        plot_box = QGroupBox(self.tr("Plot"))
        P = QFormLayout(plot_box)
        self.bin_combo = QComboBox()
        for m in _BIN_CHOICES:
            self.bin_combo.addItem(self.tr("Off") if m == 0 else self.tr("{0} min").format(m), m)
        self.bin_combo.setCurrentIndex(_BIN_CHOICES.index(10))
        self.bin_combo.setToolTip(self.tr(
            "Binned points over the data in the Light Curve tab (never across\n"
            "nights).  The Phase Fold tab always bins 50 points per cycle."))
        self.bin_combo.currentIndexChanged.connect(self._on_option_changed)
        P.addRow(self.tr("Bins:"), self.bin_combo)
        if P.labelForField(self.bin_combo) is not None:
            P.labelForField(self.bin_combo).setToolTip(self.bin_combo.toolTip())
        self.align_chk = QCheckBox(self.tr("Align series"))
        self.align_chk.setToolTip(self.tr(
            "Shift every series onto the first one's median, removing the zero-\n"
            "point offsets between observers, bands and comparison stars.  The\n"
            "period search always does this."))
        self.align_chk.toggled.connect(self._on_option_changed)
        P.addRow("", self.align_chk)

        # ── Period ──
        day_suffix = " " + self.tr("d")       # the unit symbol for days, as in "{0:.7g} d"
        per_box = QGroupBox(self.tr("Period Search"))
        Q = QVBoxLayout(per_box)
        r = QHBoxLayout()
        self.pmin_spin = QDoubleSpinBox()
        self.pmin_spin.setDecimals(4)
        self.pmin_spin.setRange(0.001, 10000.0)
        self.pmin_spin.setValue(0.02)
        self.pmin_spin.setSuffix(day_suffix)
        self.pmax_spin = QDoubleSpinBox()
        self.pmax_spin.setDecimals(3)
        self.pmax_spin.setRange(0.01, 100000.0)
        self.pmax_spin.setValue(30.0)
        self.pmax_spin.setSuffix(day_suffix)
        self.pmax_spin.setToolTip(self.tr(
            "Longest period searched, in days. It is held to the span of the "
            "data: a longer period isn't covered even once."))
        self.pmin_spin.setToolTip(self.tr(
            "Shortest period searched, in days. Lower finds faster variables "
            "but makes the search slower; 0.02 d is about 29 minutes."))
        for sp in (self.pmin_spin, self.pmax_spin):
            sp.valueChanged.connect(self._save_settings)
        from_lbl = QLabel(self.tr("From"))
        from_lbl.setToolTip(self.pmin_spin.toolTip())
        r.addWidget(from_lbl)
        r.addWidget(self.pmin_spin, 1)
        to_lbl = QLabel(self.tr("to"))
        to_lbl.setToolTip(self.pmax_spin.toolTip())
        r.addWidget(to_lbl)
        r.addWidget(self.pmax_spin, 1)
        Q.addLayout(r)
        self.night_offsets_chk = QCheckBox(self.tr("Remove nightly offsets"))
        self.night_offsets_chk.setToolTip(self.tr(
            "Centre every night of every series on its own median before the\n"
            "period search and the fold.  For short-period stars (δ Scuti,\n"
            "RR Lyrae, short eclipsing binaries) whose zero point drifts from\n"
            "night to night.  Never for slow variables (Miras, semiregulars):\n"
            "their change from night to night is the signal."))
        self.night_offsets_chk.toggled.connect(self._on_night_offsets_toggled)
        Q.addWidget(self.night_offsets_chk)
        self.search_btn = QPushButton(self.tr("Find Periods"))
        self.search_btn.setToolTip(self.tr(
            "Lomb-Scargle periodogram of the checked series, each series\n"
            "centred on its own median.  A pulsator's period is the top peak;\n"
            "an eclipsing binary's is usually twice it (two minima per orbit)."))
        self.search_btn.clicked.connect(self.find_periods)
        Q.addWidget(self.search_btn)
        self.peaks_list = QListWidget()
        self.peaks_list.setMaximumHeight(118)
        self.peaks_list.setToolTip(self.tr(
            "The strongest peaks. Click one to fold the data at it; clicking a "
            "peak on the Periodogram tab does the same."))
        self.peaks_list.itemClicked.connect(self._on_peak_clicked)
        Q.addWidget(self.peaks_list)
        r = QHBoxLayout()
        period_lbl = QLabel(self.tr("Period:"))
        r.addWidget(period_lbl)
        self.period_spin = QDoubleSpinBox()
        self.period_spin.setDecimals(7)
        self.period_spin.setRange(0.0, 100000.0)
        self.period_spin.setSingleStep(0.00001)
        self.period_spin.setSuffix(day_suffix)
        self.period_spin.setSpecialValueText(self.tr("none"))
        tip = self.tr("The period the Phase Fold tab folds at, in days. Find "
                      "Periods or a clicked peak sets it; type to fine-tune.")
        period_lbl.setToolTip(tip)
        self.period_spin.setToolTip(tip)
        self.period_spin.valueChanged.connect(lambda _v: self._fold_timer.start())
        r.addWidget(self.period_spin, 1)
        self.x2_btn = QPushButton("×2")
        self.half_btn = QPushButton("÷2")
        self.x2_btn.setToolTip(self.tr(
            "Double the period. An eclipsing binary's strongest peak is "
            "usually half its true period."))
        self.half_btn.setToolTip(self.tr("Halve the period."))
        for b, f in ((self.x2_btn, 2.0), (self.half_btn, 0.5)):
            b.setFixedWidth(36)
            b.clicked.connect(lambda _c=False, f=f: self.period_spin.setValue(self.period_spin.value() * f))
            r.addWidget(b)
        Q.addLayout(r)
        r = QHBoxLayout()
        self.vsx_period_btn = QPushButton(self.tr("VSX Period"))
        self.vsx_period_btn.setEnabled(False)
        self.vsx_period_btn.setToolTip(self.tr(
            "Fold at the period in the star's VSX record. Available when the "
            "checked series are all one star and VSX lists a period."))
        self.vsx_period_btn.clicked.connect(self._use_vsx_period)
        r.addWidget(self.vsx_period_btn, 1)
        Q.addLayout(r)
        r = QHBoxLayout()
        phase0_lbl = QLabel(self.tr("Phase 0:"))
        r.addWidget(phase0_lbl)
        self.phase0_combo = QComboBox()
        self.phase0_combo.addItem(self.tr("Minimum light"), "min")
        self.phase0_combo.addItem(self.tr("Maximum light"), "max")
        self.phase0_combo.addItem(self.tr("VSX epoch"), "vsx")
        self.phase0_combo.setToolTip(self.tr(
            "Where phase 0 sits: the faintest or brightest part of the folded\n"
            "curve, or the epoch in the star's VSX record (maximum light for a\n"
            "pulsator, minimum for an eclipsing binary)."))
        phase0_lbl.setToolTip(self.phase0_combo.toolTip())
        self.phase0_combo.currentIndexChanged.connect(self._on_option_changed)
        r.addWidget(self.phase0_combo, 1)
        Q.addLayout(r)

        # ── Save ──
        save_row = QHBoxLayout()
        self.reset_btn = make_reset_button(self)
        self.reset_btn.clicked.connect(self._reset_to_factory)
        self.save_plot_btn = QPushButton(self.tr("Save Plot…"))
        self.save_plot_btn.setToolTip(self.tr("The plot in the open tab: 300 dpi PNG, PDF or SVG."))
        self.save_plot_btn.clicked.connect(self.save_plot)
        self.save_data_btn = QPushButton(self.tr("Save Data…"))
        self.save_data_btn.setToolTip(self.tr(
            "The checked series as CSV in the AAVSO data-download layout,\n"
            "for opening here again (offline) or in other software."))
        self.save_data_btn.clicked.connect(self.save_data)
        save_row.addWidget(self.reset_btn)
        save_row.addStretch(1)
        save_row.addWidget(self.save_plot_btn)
        save_row.addWidget(self.save_data_btn)

        left = QWidget()
        L = QVBoxLayout(left)
        L.setContentsMargins(0, 0, 0, 0)
        L.addWidget(data_box, 1)
        L.addWidget(plot_box)
        L.addWidget(per_box)
        L.addLayout(save_row)

        # ── Plots ──
        self.tabs = QTabWidget()
        self.lc_plot = SciPlotWidget(self)
        self.pg_plot = SciPlotWidget(self)
        self.fold_plot = SciPlotWidget(self)
        self.tabs.addTab(self.lc_plot, self.tr("Light Curve"))
        self.tabs.addTab(self.pg_plot, self.tr("Periodogram"))
        self.tabs.addTab(self.fold_plot, self.tr("Phase Fold"))
        self.pg_plot.canvas.mpl_connect("button_press_event", self._on_pg_click)
        self._dirty = {0, 1, 2}
        self.tabs.currentChanged.connect(self._draw_current)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)
        split.addWidget(left)
        split.addWidget(self.tabs)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setSizes([370, 910])

        self.status_label = QLabel(self.tr(
            "Open AAVSO files, or download a star from AAVSO.  No frames needed."))
        self.status_label.setWordWrap(True)
        self.status_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.cancel_btn = QPushButton(self.tr("Cancel"))
        self.cancel_btn.setVisible(False)
        self.cancel_btn.clicked.connect(self._cancel_jobs)

        main = QVBoxLayout(self)
        main.addWidget(split, 1)
        st = QHBoxLayout()
        st.addWidget(self.status_label, 3)
        st.addWidget(self.progress, 1)
        st.addWidget(self.cancel_btn)
        main.addLayout(st)
        from setiastro.saspro.help_support import make_help_button
        help_row = QHBoxLayout()
        help_row.setContentsMargins(0, 0, 0, 0)
        help_row.addStretch(1)
        help_row.addWidget(make_help_button("exoplanet", self))
        main.addLayout(help_row)

        self._factory = snapshot_controls(self, exclude=(self.period_spin, self.tabs))
        self._load_settings()
        self._redraw()

    # ───────────────────────── settings ─────────────────────────

    def _settings(self):
        return QSettings()

    def _load_settings(self):
        s = self._settings()
        try:
            m = int(s.value("AAVSOLightCurves/bin_min", 10))
            if m in _BIN_CHOICES:
                self.bin_combo.setCurrentIndex(_BIN_CHOICES.index(m))
            self.align_chk.setChecked(s.value("AAVSOLightCurves/align", False, type=bool))
            self.pmin_spin.setValue(float(s.value("AAVSOLightCurves/pmin", 0.02)))
            self.pmax_spin.setValue(float(s.value("AAVSOLightCurves/pmax", 30.0)))
            self.night_offsets_chk.setChecked(s.value("AAVSOLightCurves/night_offsets", False, type=bool))
            i = self.phase0_combo.findData(str(s.value("AAVSOLightCurves/phase0", "min")))
            if i >= 0:
                self.phase0_combo.setCurrentIndex(i)
        except Exception:
            pass

    def _save_settings(self, *_a):
        s = self._settings()
        try:
            s.setValue("AAVSOLightCurves/bin_min", int(self.bin_combo.currentData()))
            s.setValue("AAVSOLightCurves/align", self.align_chk.isChecked())
            s.setValue("AAVSOLightCurves/pmin", self.pmin_spin.value())
            s.setValue("AAVSOLightCurves/pmax", self.pmax_spin.value())
            s.setValue("AAVSOLightCurves/night_offsets", self.night_offsets_chk.isChecked())
            s.setValue("AAVSOLightCurves/phase0", str(self.phase0_combo.currentData()))
        except Exception:
            pass

    def _reset_to_factory(self):
        from setiastro.saspro.widgets.factory_reset import restore_controls
        restore_controls(self._factory)
        self._save_settings()

    def set_ident(self, name: str):
        if name:
            self.ident_edit.setText(name)

    # ───────────────────────── loading ─────────────────────────

    def open_files(self):
        s = self._settings()
        start = s.value("AAVSOLightCurves/last_dir", os.path.expanduser("~"), type=str)
        paths, _ = QFileDialog.getOpenFileNames(
            self, self.tr("Open AAVSO Files"), start,
            self.tr("AAVSO files (*.txt *.csv *.dat *.tsv);;All files (*)"))
        if not paths:
            return
        s.setValue("AAVSOLightCurves/last_dir", os.path.dirname(paths[0]))
        self._start_job(_Job(load_files_job, list(paths), dict(self._stars)),
                        self.tr("Reading {0} file(s)…").format(len(paths)), self._on_files_loaded)

    def download(self):
        ident = " ".join(self.ident_edit.text().split())
        if not ident:
            from setiastro.saspro.widgets.guide_hint import point_at
            point_at(self.ident_edit, self.tr(
                "Type the star's name here (for example V336 Aps), then press "
                "Enter or click Download from AAVSO."))
            return
        fromjd = tojd = None
        if not self.all_dates_chk.isChecked():
            d0, d1 = self.from_date.date(), self.to_date.date()
            if d1 < d0:
                d0, d1 = d1, d0
            fromjd = jd_from_datetime(datetime(d0.year(), d0.month(), d0.day()))
            tojd = jd_from_datetime(datetime(d1.year(), d1.month(), d1.day())) + 1.0
        self._start_job(_Job(download_job, ident, fromjd, tojd, dict(self._stars)),
                        self.tr("Downloading {0} from AAVSO…").format(ident), self._on_downloaded)

    def _start_job(self, job, text, on_done):
        if self._jobs:
            return
        self._jobs.append(job)
        _LIVE_JOBS.add(job)
        job.progressed.connect(self._on_job_progress)
        job.succeeded.connect(on_done)
        job.failed.connect(self._on_job_failed)
        job.finished.connect(lambda j=job: self._job_finished(j))
        job.finished.connect(lambda j=job: _reap(j))
        self._set_busy(True, text)
        job.start()

    def _set_busy(self, busy: bool, text: str = ""):
        for w in (self.open_btn, self.download_btn, self.clear_btn, self.search_btn):
            w.setEnabled(not busy)
        self.progress.setVisible(busy)
        self.cancel_btn.setVisible(busy)
        if busy:
            self.progress.setRange(0, 0)
        if text:
            self.status_label.setText(text)

    def _cancel_jobs(self):
        for j in list(self._jobs):
            if hasattr(j, "cancel"):
                j.cancel()

    def _job_finished(self, job):
        if job in self._jobs:
            self._jobs.remove(job)
        if not self._closed and not self._jobs:
            self._set_busy(False)

    def _on_job_progress(self, done: int, total: int, text: str):
        if self._closed:
            return
        if text == "bytes":
            self.status_label.setText(self.tr("Downloading from AAVSO… {0:.1f} MB").format(done / 1e6))
            return
        if total > 0:
            self.progress.setRange(0, total)
            self.progress.setValue(done)
        else:
            self.progress.setRange(0, 0)
        if text:
            self.status_label.setText(text)

    def _on_job_failed(self, msg: str):
        if self._closed:
            return
        if not msg:
            self.status_label.setText(self.tr("Canceled."))
            return
        self.status_label.setText(self.tr("Failed: {0}").format(msg))
        QMessageBox.warning(self, self.tr("AAVSO Light Curves"), msg)

    def _on_files_loaded(self, res: dict):
        if self._closed:
            return
        n_new, n_dup = self._merge(res["df"], res["stars"])
        limits = sum(m.get("limits", 0) for m in res["metas"])
        bad = sum(m.get("bad", 0) for m in res["metas"])
        parts = [self.tr("Read {0} of {1} file(s): {2} observations added").format(
            res["n_files"] - len(res["errors"]), res["n_files"], n_new)]
        if n_dup:
            parts.append(self.tr("{0} already loaded").format(n_dup))
        if limits:
            parts.append(self.tr("{0} fainter-than limits left out").format(limits))
        if bad:
            parts.append(self.tr("{0} unreadable rows").format(bad))
        self.status_label.setText("; ".join(parts) + ".")
        if res["errors"]:
            lines = [f"{os.path.basename(p)}: {e}" for p, e in res["errors"][:12]]
            if len(res["errors"]) > 12:
                lines.append(self.tr("… and {0} more").format(len(res["errors"]) - 12))
            QMessageBox.warning(self, self.tr("Open AAVSO Files"),
                                self.tr("These files were not read:") + "\n\n" + "\n".join(lines))

    def _on_downloaded(self, res: dict):
        if self._closed:
            return
        vsx = res["vsx"]
        df = res["df"]
        if df.empty:
            self._merge(df, res["stars"])
            self.status_label.setText(self.tr("AAVSO has no observations of {0} in that date range.").format(vsx["name"]))
            return
        n_new, n_dup = self._merge(df, res["stars"])
        meta = res["meta"]
        parts = [self.tr("AAVSO: {0} observations of {1} by {2} observer(s), {3} → {4}").format(
            len(df), vsx["name"], df["obs"].nunique(), iso_date(df["t_raw"].min()),
            iso_date(df["t_raw"].max()))]
        if n_dup:
            parts.append(self.tr("{0} already loaded").format(n_dup))
        if meta.get("limits"):
            parts.append(self.tr("{0} fainter-than limits left out").format(meta["limits"]))
        if meta.get("failed"):
            parts.append(self.tr("{0} that failed AAVSO validation left out").format(meta["failed"]))
        self.status_label.setText("; ".join(parts) + ".")

    def _merge(self, df: pd.DataFrame, stars: dict):
        """Add rows; the same observation from a file and from AAVSO counts once."""
        self._stars.update(stars or {})
        if df is None or df.empty:
            self._refresh_vsx_button()
            return 0, 0
        if "t" not in df.columns:
            df = df.assign(t=df["t_raw"], tkind=df["tsys"])
        before = len(self._df)
        both = (df.reset_index(drop=True) if self._df.empty
                else pd.concat([self._df.drop(columns=["series"], errors="ignore"), df],
                               ignore_index=True))
        k = pd.DataFrame({"s": both["skey"], "o": both["obs"], "b": both["band"],
                          "t": np.round(both["t_raw"].to_numpy(np.float64), 4),
                          "m": np.round(both["mag"].to_numpy(np.float64), 3)})
        dup = k.duplicated().to_numpy()
        both = both.loc[~dup].reset_index(drop=True)
        n_new = len(both) - before
        n_dup = len(df) - n_new
        both["series"] = [self._series_key(r) for r in both[["skey", "obs", "band", "mtype"]].itertuples(index=False)]
        self._df = both
        self._rebuild_series_tree()
        self._period_result = None
        self._pg_cache = None
        self.peaks_list.clear()
        self._refresh_vsx_button()
        self._redraw()
        return n_new, max(n_dup, 0)

    @staticmethod
    def _series_key(r) -> str:
        return f"{r.skey}|{r.obs}|{r.band}|{'DIF' if str(r.mtype).upper() == 'DIF' else ''}"

    def clear_data(self):
        self._df = self._df.iloc[0:0].copy()
        self._stars = {}
        self._period_result = None
        self._pg_cache = None
        self.peaks_list.clear()
        self.series_tree.clear()
        self.period_spin.setValue(0.0)
        self._refresh_vsx_button()
        self._redraw()
        self.status_label.setText(self.tr("Cleared."))

    # ───────────────────────── series list ─────────────────────────

    def _rebuild_series_tree(self):
        old = {}
        for i in range(self.series_tree.topLevelItemCount()):
            it = self.series_tree.topLevelItem(i)
            old[it.data(0, Qt.ItemDataRole.UserRole)] = it.checkState(0) == Qt.CheckState.Checked
        df = self._df
        n_stars = df["skey"].nunique()
        groups = df.groupby("series", sort=False).indices
        order = sorted(groups, key=lambda k: -len(groups[k]))
        n_checked = sum(1 for k in order if old.get(k))
        self.series_tree.blockSignals(True)
        self.series_tree.clear()
        from setiastro.saspro.exoplanet_sciplot import MAX_SERIES
        for key in order:
            idx = groups[key]
            skey, obs, band, dif = key.split("|")
            star = str(df["star"].iloc[idx[0]])
            label = f"{obs} · {band}" + (f" · {star}" if n_stars > 1 else "") + (" (DIF)" if dif else "")
            t = df["t_raw"].to_numpy(np.float64)[idx]
            nights = int(night_groups(t).max()) + 1 if t.size else 0
            it = QTreeWidgetItem([label, str(len(idx)), str(nights)])
            it.setData(0, Qt.ItemDataRole.UserRole, key)
            it.setTextAlignment(1, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            it.setTextAlignment(2, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            srcs = sorted(set(df["source"].iloc[idx]))
            it.setToolTip(0, f"{star}\n{iso_date(t.min())} → {iso_date(t.max())}\n"
                             + ", ".join(srcs[:4]) + (" …" if len(srcs) > 4 else ""))
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            if key in old:
                on = old[key]
            else:
                on = n_checked < MAX_SERIES
                n_checked += int(on)
            it.setCheckState(0, Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
            self.series_tree.addTopLevelItem(it)
        self.series_tree.blockSignals(False)

    def _check_all(self, on: bool):
        self.series_tree.blockSignals(True)
        for i in range(self.series_tree.topLevelItemCount()):
            self.series_tree.topLevelItem(i).setCheckState(
                0, Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
        self.series_tree.blockSignals(False)
        self._on_series_toggled()

    def _on_series_toggled(self, *_a):
        self._period_result = None
        self._pg_cache = None
        self.peaks_list.clear()
        self._refresh_vsx_button()
        self._redraw_timer.start()

    def _checked_keys(self) -> list:
        out = []
        for i in range(self.series_tree.topLevelItemCount()):
            it = self.series_tree.topLevelItem(i)
            if it.checkState(0) == Qt.CheckState.Checked:
                out.append(it.data(0, Qt.ItemDataRole.UserRole))
        return out

    def _checked_series(self) -> list:
        """[{key, label, star, t, y, err, tkind}] for the checked rows, list order."""
        keys = self._checked_keys()
        if not keys or self._df.empty:
            return []
        df = self._df
        groups = df.groupby("series", sort=False).indices
        labels = {self.series_tree.topLevelItem(i).data(0, Qt.ItemDataRole.UserRole):
                  self.series_tree.topLevelItem(i).text(0)
                  for i in range(self.series_tree.topLevelItemCount())}
        t_all = df["t"].to_numpy(np.float64)
        y_all = df["mag"].to_numpy(np.float64)
        e_all = df["err"].to_numpy(np.float64)
        k_all = df["tkind"].to_numpy(object)
        out = []
        for key in keys:
            idx = groups.get(key)
            if idx is None or not len(idx):
                continue
            o = idx[np.argsort(t_all[idx], kind="stable")]
            out.append({"key": key, "label": labels.get(key, key), "skey": key.split("|")[0],
                        "star": str(df["star"].iloc[o[0]]), "t": t_all[o], "y": y_all[o],
                        "err": e_all[o], "tkind": set(k_all[o])})
        if self.align_chk.isChecked() and len(out) > 1:
            ref = float(np.nanmedian(out[0]["y"]))
            for s in out[1:]:
                s["y"] = s["y"] - float(np.nanmedian(s["y"])) + ref
        return out

    def _point_at_series(self):
        """Nothing checked: show where to load data, or where to check a series."""
        from setiastro.saspro.widgets.guide_hint import point_at
        if self.series_tree.topLevelItemCount() == 0:
            point_at(self.open_btn, self.tr(
                "Load observations first: click Open AAVSO Files…, or type a "
                "star's name below and click Download from AAVSO."))
        else:
            point_at(self.series_tree, self.tr(
                "Tick the box next to at least one series in this list."))

    # ───────────────────────── star info ─────────────────────────

    def _single_star(self, series=None):
        series = self._checked_series() if series is None else series
        keys = {s["skey"] for s in series}
        if len(keys) != 1:
            return None
        return self._stars.get(next(iter(keys)))

    def _refresh_vsx_button(self):
        info = self._single_star()
        vsx = (info or {}).get("vsx") or {}
        p = vsx.get("period", math.nan)
        if p is not None and math.isfinite(p) and p > 0:
            self.vsx_period_btn.setEnabled(True)
            self.vsx_period_btn.setText(self.tr("VSX Period: {0:.7g} d").format(p))
        else:
            self.vsx_period_btn.setEnabled(False)
            self.vsx_period_btn.setText(self.tr("VSX Period"))

    def _use_vsx_period(self):
        vsx = ((self._single_star() or {}).get("vsx") or {})
        p = vsx.get("period", math.nan)
        if p is not None and math.isfinite(p) and p > 0:
            self.period_spin.setValue(float(p))
            self.tabs.setCurrentWidget(self.fold_plot)

    def _title(self, series, extra: str = "") -> str:
        stars = []
        for s in series:
            if s["star"] not in stars:
                stars.append(s["star"])
        parts = [", ".join(stars[:3]) + (" …" if len(stars) > 3 else "")]
        info = self._single_star(series)
        vsx = (info or {}).get("vsx") or {}
        if vsx.get("type"):
            parts.append(vsx["type"])
        if extra:
            parts.append(extra)
        return "  ·  ".join(p for p in parts if p)

    # ───────────────────────── drawing ─────────────────────────

    def _redraw(self):
        """Everything is stale; draw the open tab now, the others when opened
        (a hidden canvas has no size to lay a figure out in)."""
        if self._closed:
            return
        self._dirty = {0, 1, 2}
        self._draw_current()

    def _draw_current(self, *_a):
        if self._closed:
            return
        i = self.tabs.currentIndex()
        if i not in self._dirty:
            return
        self._dirty.discard(i)
        series = self._checked_series()
        (self._draw_light_curve, self._draw_periodogram, self._draw_fold)[i](series)

    def _on_option_changed(self, *_a):
        self._save_settings()
        self._redraw_timer.start()

    def _on_night_offsets_toggled(self, *_a):
        self._period_result = None          # it searched different data
        self._pg_cache = None
        self.peaks_list.clear()
        self._on_option_changed()

    def _analysis_series(self, series):
        """The series the period search and the fold use: with Remove nightly
        offsets on, each night moved onto its series' median."""
        if not self.night_offsets_chk.isChecked():
            return series
        out = []
        for s in series:
            g = night_groups(s["t"])
            y = center_series(s["y"], g) + float(np.nanmedian(s["y"]))
            out.append({**s, "y": y})
        return out

    def _time_axis(self, series):
        kinds = set().union(*[s["tkind"] for s in series]) if series else set()
        t0 = math.floor(min(float(np.nanmin(s["t"])) for s in series))
        if kinds == {"BJD_TDB"}:
            lab = r"BJD$_\mathrm{TDB}$ − " + f"{t0:.0f}"
        elif kinds <= {"JD"}:
            lab = r"JD$_\mathrm{UTC}$ − " + f"{t0:.0f}"
        else:
            lab = self.tr("JD − {0:.0f}  (JD / HJD as recorded)").format(t0)
        return t0, lab

    def _draw_light_curve(self, series):
        from setiastro.saspro import exoplanet_sciplot as sp
        fig = self.lc_plot.figure
        if not series:
            sp.draw_message(fig, self.tr("Open AAVSO files or download a star, then check a series")
                            if self._df.empty else self.tr("Check a series in the list"))
            self.lc_plot.refresh()
            return
        t0, xlabel = self._time_axis(series)
        t_all = np.concatenate([s["t"] for s in series])
        g_all = night_groups(t_all)
        n_nights = int(g_all.max()) + 1
        panels = None
        if 1 < n_nights <= 6:
            panels = []
            for k in range(n_nights):
                tk = t_all[g_all == k]
                panels.append((float(tk.min()) - t0, float(tk.max()) - t0, iso_date(float(tk.min()))))
        bmin = int(self.bin_combo.currentData() or 0)
        data, start = [], 0
        for s in series:
            n = s["t"].size
            g = g_all[start:start + n]
            start += n
            e = s["err"] if n <= MAX_ERRORBAR_POINTS else None
            data.append({"label": s["label"], "x": s["t"] - t0, "y": s["y"],
                         "err": (e if e is not None and np.any(np.isfinite(e)) else None),
                         "group": g})
        extra = self.tr("{0} observations").format(int(t_all.size))
        if len(series) > sp.MAX_SERIES:
            extra = self.tr("first {0} of {1} checked series").format(sp.MAX_SERIES, len(series))
        sp.draw_light_curves(fig, data, panels=panels, units="mag", y_is_mag=True, stack=False,
                             clip_outliers=True,
                             bin_w=bmin / 1440.0, bin_label=(self.tr("{0}-min bins").format(bmin) if bmin else ""),
                             xlabel=xlabel, title=self._title(series, extra),
                             ylabel=(self.tr("Magnitude (series aligned)") if self.align_chk.isChecked()
                                     and len(series) > 1 else self.tr("Magnitude")))
        self.lc_plot.refresh()

    def _draw_periodogram(self, series):
        from setiastro.saspro import exoplanet_sciplot as sp
        fig = self.pg_plot.figure
        r = self._period_result
        if r is None:
            sp.draw_message(fig, self.tr("Find Periods computes the periodogram of the checked series")
                            if series else self.tr("Check a series in the list"))
            self.pg_plot.refresh()
            return
        if self._pg_cache is None:
            self._pg_cache = sp.decimate_periodogram(1.0 / r.freq, r.power)
        per, pw = self._pg_cache
        marks = []
        P = self.period_spin.value()
        if P > 0:
            marks.append((P, self.tr("folded at {0:.7g} d").format(P), "chosen"))
        vsx = ((self._single_star(series) or {}).get("vsx") or {})
        vp = vsx.get("period", math.nan)
        if vp is not None and math.isfinite(vp) and r.pmin <= vp <= r.pmax:
            marks.append((float(vp), self.tr("VSX {0:.7g} d").format(vp), "ref"))
        note = self.tr("{0} points over {1:.1f} d").format(r.n_points, r.baseline)
        if r.coarse:
            note += self.tr(", coarse grid")
        sp.draw_periodogram(fig, per, pw, peaks=r.peaks, marks=marks, title=self._title(series, note),
                            xlabel=self.tr("Period (days)"), ylabel=self.tr("Lomb-Scargle power"))
        self.pg_plot.refresh()

    def _fold_epoch(self, series, P):
        mode = self.phase0_combo.currentData()
        if mode == "vsx":
            vsx = ((self._single_star(series) or {}).get("vsx") or {})
            ep = vsx.get("epoch", math.nan)
            if ep is not None and math.isfinite(ep):
                return float(ep), self.tr("the VSX epoch")
            mode = "min"
        t = np.concatenate([s["t"] for s in series])
        y = center_series(np.concatenate([s["y"] for s in series]),
                          np.concatenate([np.full(s["t"].size, i) for i, s in enumerate(series)]))
        ep = extreme_light_epoch(t, y, P, which=mode)
        return ep, (self.tr("minimum light") if mode == "min" else self.tr("maximum light"))

    def _draw_fold(self, series):
        from setiastro.saspro import exoplanet_sciplot as sp
        fig = self.fold_plot.figure
        P = self.period_spin.value()
        if not series:
            sp.draw_message(fig, self.tr("Check a series in the list"))
            self.fold_plot.refresh()
            return
        if not P > 0:
            sp.draw_message(fig, self.tr("Choose a period: Find Periods, click a peak, or type one"))
            self.fold_plot.refresh()
            return
        series = self._analysis_series(series)
        ep, how = self._fold_epoch(series, P)
        data = []
        for s in series:
            e = s["err"] if s["t"].size <= MAX_ERRORBAR_POINTS else None
            data.append({"label": s["label"], "phase": phase_of(s["t"], P, ep), "y": s["y"],
                         "err": (e if e is not None and np.any(np.isfinite(e)) else None)})
        title = self._title(series, self.tr("P = {0:.7g} d, phase 0 at {1}").format(P, how))
        sp.draw_phase_fold(fig, data, title=title, xlabel=self.tr("Phase"),
                           ylabel=(self.tr("Magnitude (series aligned)") if self.align_chk.isChecked()
                                   and len(series) > 1 else self.tr("Magnitude")),
                           bin_label=self.tr("binned (50 per cycle)"))
        self.fold_plot.refresh()

    # ───────────────────────── period search ─────────────────────────

    def find_periods(self):
        series = self._checked_series()
        if not series:
            self._point_at_series()
            return
        series = self._analysis_series(series)
        t = np.concatenate([s["t"] for s in series])
        y = np.concatenate([s["y"] for s in series])
        e = np.concatenate([s["err"] for s in series])
        g = np.concatenate([np.full(s["t"].size, i) for i, s in enumerate(series)])
        if not self._period_range_fits(t):
            return
        job = _PeriodJob((t, y, e, g, self.pmin_spin.value(), self.pmax_spin.value()), {})
        self._jobs.append(job)
        _LIVE_JOBS.add(job)
        job.succeeded.connect(self._on_periods)
        job.failed.connect(self._on_job_failed)
        job.finished.connect(lambda j=job: self._job_finished(j))
        job.finished.connect(lambda j=job: _reap(j))
        self._set_busy(True, self.tr("Computing the periodogram of {0} points…").format(t.size))
        self.cancel_btn.setVisible(False)
        job.start()

    def _period_range_fits(self, t) -> bool:
        """The search needs min < max, with max held to the data's span. When
        the boxes don't fit this data, offer a range that does (sets the boxes;
        True = search now). True as well when the search itself will report
        the data problem (too few points, one time)."""
        tt = np.asarray(t, dtype=np.float64)
        tt = tt[np.isfinite(tt)]
        if tt.size < 10:
            return True
        span = float(tt.max() - tt.min())
        if span <= 0:
            return True
        pmin, pmax = float(self.pmin_spin.value()), float(self.pmax_spin.value())
        if 0 < pmin < min(pmax, span):
            return True
        lo, hi = (pmax, pmin) if pmin > pmax else (pmin, pmax)
        hi = min(hi, span)
        if not (0 < lo < hi):
            lo = 0.02 if 0.02 < hi else hi / 10.0
        lo = max(lo, self.pmin_spin.minimum())
        if not lo < hi:
            return True
        from setiastro.saspro.widgets.action_prompt import Action, ask_action
        if ask_action(
                self, self.tr("Find Periods"),
                self.tr("The period range ({0:g} to {1:g} d) doesn't fit this data: "
                        "the search needs the minimum below the maximum, and the "
                        "maximum is held to the {2:.3g}-day span of the "
                        "observations.").format(pmin, pmax, span),
                [Action("fix", self.tr("Search {0:g} to {1:g} d").format(lo, hi),
                        "recommended",
                        self.tr("Sets the period range to fit this data and searches."))]
                ) != "fix":
            return False
        self.pmin_spin.setValue(lo)
        self.pmax_spin.setValue(hi)
        return True

    def _on_periods(self, r: PeriodResult):
        if self._closed:
            return
        self._period_result = r
        self._pg_cache = None
        self.peaks_list.clear()
        for p, pw in r.peaks:
            hours = p * 24.0
            txt = (self.tr("{0:.7g} d  ({1:.3f} h)   power {2:.3f}").format(p, hours, pw) if hours < 48
                   else self.tr("{0:.7g} d   power {1:.3f}").format(p, pw))
            it = QListWidgetItem(txt)
            it.setData(Qt.ItemDataRole.UserRole, p)
            self.peaks_list.addItem(it)
        if r.peaks:
            self.period_spin.blockSignals(True)
            self.period_spin.setValue(r.peaks[0][0])
            self.period_spin.blockSignals(False)
        msg = self.tr("Periodogram: best period {0:.7g} d of {1} points.").format(
            r.peaks[0][0], r.n_points) if r.peaks else self.tr("Periodogram: no peak found.")
        if r.peaks:
            msg += " " + self.tr("Click a peak in the list, or on the plot, "
                                 "to fold the data at it.")
        if r.coarse:
            msg += " " + self.tr("The grid was capped at 3 million periods (coarser than "
                                 "10× oversampling): narrow the period range for full resolution.")
        self.status_label.setText(msg)
        self._redraw()
        self.tabs.setCurrentWidget(self.pg_plot)

    def _on_peak_clicked(self, it: QListWidgetItem):
        p = it.data(Qt.ItemDataRole.UserRole)
        if p:
            self.period_spin.setValue(float(p))
            self.tabs.setCurrentWidget(self.fold_plot)

    def _on_pg_click(self, ev):
        r = self._period_result
        tb = self.pg_plot.toolbar
        if r is None or ev.inaxes is None or ev.xdata is None or getattr(tb, "mode", "") != "":
            return
        p = float(ev.xdata)
        if not p > 0:
            return
        f = 1.0 / r.freq
        m = (f >= p / 1.03) & (f <= p * 1.03)          # the tallest peak within ±3 %
        if not np.any(m):
            return
        i = np.flatnonzero(m)[int(np.argmax(r.power[m]))]
        self.period_spin.setValue(float(f[i]))

    def _on_period_settled(self):
        if self._closed:
            return
        self._dirty |= {1, 2}               # the fold, and the periodogram's marker
        self._draw_current()

    # ───────────────────────── saving ─────────────────────────

    def _file_stem(self) -> str:
        series = self._checked_series()
        name = series[0]["star"] if series else "aavso"
        return re.sub(r"[^A-Za-z0-9_+-]+", "_", name).strip("_") or "aavso"

    def save_plot(self):
        w = self.tabs.currentWidget()
        tab = ("light_curve", "periodogram", "phase_fold")[self.tabs.currentIndex()]
        s = self._settings()
        start = os.path.join(s.value("AAVSOLightCurves/last_dir", os.path.expanduser("~"), type=str),
                             f"{self._file_stem()}_{tab}.png")
        path, _ = QFileDialog.getSaveFileName(self, self.tr("Save Plot"), start,
                                              "PNG image, 300 dpi (*.png);;PDF (*.pdf);;SVG (*.svg)")
        if not path:
            return
        try:
            w.save(path)
        except Exception as e:
            QMessageBox.critical(self, self.tr("Save Plot"), self.tr("Could not save:\n{0}").format(e))
            return
        self.status_label.setText(self.tr("Saved {0}").format(path))

    def save_data(self):
        keys = set(self._checked_keys())
        if not keys:
            self._point_at_series()
            return
        s = self._settings()
        start = os.path.join(s.value("AAVSOLightCurves/last_dir", os.path.expanduser("~"), type=str),
                             f"{self._file_stem()}_aavso.csv")
        path, _ = QFileDialog.getSaveFileName(self, self.tr("Save Data"), start, "CSV (*.csv)")
        if not path:
            return
        df = self._df[self._df["series"].isin(keys)].sort_values("t_raw", kind="stable")
        try:
            write_csv(df, path)
        except Exception as e:
            QMessageBox.critical(self, self.tr("Save Data"), self.tr("Could not save:\n{0}").format(e))
            return
        self.status_label.setText(self.tr("Saved {0} observations to {1}").format(len(df), path))

    # ───────────────────────── lifetime ─────────────────────────

    def closeEvent(self, ev):
        self._closed = True
        self._redraw_timer.stop()
        self._fold_timer.stop()
        for j in list(self._jobs):
            if hasattr(j, "cancel"):
                j.cancel()
            for sig in ("progressed", "succeeded", "failed"):
                try:
                    getattr(j, sig).disconnect()
                except (TypeError, RuntimeError, AttributeError):
                    pass
        self._jobs.clear()
        super().closeEvent(ev)
