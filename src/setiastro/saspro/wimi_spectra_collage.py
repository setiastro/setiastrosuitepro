# src/setiastro/saspro/wimi_spectra_collage.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""
Star Spectra for What's In My Image: each star's cutout from the user's image
beside its Gaia XP spectrum, on one self-contained HTML page that needs no
network. The page sorts and searches the stars, finds each one on a map of the
image, opens a star full size with its spectrum in physical units, overlays
pinned spectra to compare them, and saves the collage as a JPG or PNG (or the
page itself) from buttons in the page, exactly as it is shown.

    rgb   = qimage_to_rgb(main_pixmap.toImage())        # what WIMI displays
    stars = collect_stars(lib, wcs, w, h, results, "results", 100)
    html  = build_page(stars, rgb, image_name=..., release=..., ...)

Stars come from the local XP library (every library star inside the frame).
"results" keeps those a search result names; "brightest" keeps the brightest
and still names them from the results. A result names the library star nearest
to it within 3" (stars: SIMBAD's J2000 position against Gaia's 2016 epoch) or
1" (anything else: a galaxy nucleus or quasar Gaia measured itself). A star
result whose catalog V is more than 1.5 mag from the XP V names a different,
fainter star the library does not hold, and is dropped.

Temperatures are estimates: Ballesteros (2012) on the Landolt-calibrated
synthetic B-V of gaia_xp_photometry, with no reddening correction. On Pickles
dwarfs smoothed to XP resolution (2026-12-04) that lands within ~150 K from F0
to K3, 3-6 % hot for A stars, 200-550 K hot for M dwarfs, and far too cool for
O and B stars, whose B-V saturates (the page says "> 12,000 K" there). WIMI's
blackbody fit to the XP continuum did worse at both ends (A0V 12,100 K, M4V
2,100 K) and its synthetic BP-RP sat 0.7-1.0 mag blue, so neither is used.
"""
from __future__ import annotations

import base64
import io
import json
import math
import re
from datetime import datetime
from typing import Dict, List, Optional, Sequence
from urllib.parse import quote

import numpy as np
from PyQt6.QtCore import QCoreApplication, QSettings
from PyQt6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel,
                             QSpinBox, QVBoxLayout)

CUTOUT_PX = 128            # image pixels baked per star; the page's Zoom shows the middle
MAP_MAX_PX = 1600          # long side of the image map embedded in the page
MATCH_STAR_ARCSEC = 3.0    # SIMBAD J2000 positions against Gaia's 2016 epoch: proper motion
MATCH_OTHER_ARCSEC = 1.0   # a galaxy nucleus or quasar that Gaia measured itself
MAX_DMAG = 1.5             # a star result's V this far from the XP V names another star
DEFAULT_MAX_STARS = 100
_HOT_TEFF = 12000.0        # Ballesteros on B-V saturates above this: print "> 12,000 K"


def _t(s: str) -> str:
    return QCoreApplication.translate("WIMIStarSpectra", s)


def _num(v) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _r(v, nd: int) -> Optional[float]:
    f = _num(v)
    return None if f is None else round(f, nd)


_STAR_WORD = re.compile(r"\bstar\b", re.IGNORECASE)


def _is_starlike(obj: dict) -> bool:
    """SIMBAD otypes of stars carry a '*' (*, V*, PM*, **, EB*...); WIMI's
    long names say "star" (not "Starburst")."""
    return "*" in str(obj.get("short_type") or "") or bool(
        _STAR_WORD.search(str(obj.get("long_type") or "")))


def _unit_vectors(ra_deg, dec_deg) -> np.ndarray:
    ra = np.radians(np.asarray(ra_deg, dtype=np.float64))
    dec = np.radians(np.asarray(dec_deg, dtype=np.float64))
    cd = np.cos(dec)
    return np.column_stack([cd * np.cos(ra), cd * np.sin(ra), np.sin(dec)])


def _chord(arcsec: float) -> float:
    return 2.0 * math.sin(math.radians(arcsec / 3600.0) / 2.0)


def _world_to_pixel(w, ra, dec):
    try:
        x, y = w.world_to_pixel_values(ra, dec)
    except Exception:
        x, y = w.wcs_world2pix(ra, dec, 0)
    return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)


# ── stars ──────────────────────────────────────────────────────────────────────

def field_stars(lib, wcs, width: int, height: int) -> List[dict]:
    """Every library star whose centre lies inside the frame:
    [{"sid", "ra", "dec", "G", "x", "y"}], brightest first."""
    from setiastro.saspro.gaia_xp_photometry import _frame_boxes
    w = wcs.celestial if getattr(wcs, "naxis", 2) > 2 else wcs
    rows: Dict[int, tuple] = {}
    for box in _frame_boxes(w, int(width), int(height)):
        for sid, ra, dec, g in lib.sources_in_box(*box):
            rows.setdefault(int(sid), (float(ra), float(dec), g))
    if not rows:
        return []
    sids = list(rows)
    ra = np.array([rows[s][0] for s in sids])
    dec = np.array([rows[s][1] for s in sids])
    x, y = _world_to_pixel(w, ra, dec)
    out = []
    for i, sid in enumerate(sids):
        if not (np.isfinite(x[i]) and np.isfinite(y[i])):
            continue
        if not (0 <= x[i] < width and 0 <= y[i] < height):
            continue
        g = _num(rows[sid][2])
        out.append({"sid": sid, "ra": float(ra[i]), "dec": float(dec[i]),
                    "G": g, "x": float(x[i]), "y": float(y[i])})
    out.sort(key=lambda s: (s["G"] is None, s["G"] if s["G"] is not None else 0.0))
    return out


def name_stars(stars: List[dict], results: Sequence[dict]) -> None:
    """Attach the search results to the library stars they name, in place:
    each result goes to the library star nearest it within its radius, so a
    pair 2" apart doesn't take one SIMBAD name twice. Fills st["names"] =
    [(sep_arcsec, result), ...], closest first."""
    for st in stars:
        st["names"] = []
    if not stars or not results:
        return
    from scipy.spatial import cKDTree
    objs = []
    for obj in results:
        ra, dec = _num(obj.get("ra")), _num(obj.get("dec"))
        if ra is not None and dec is not None and str(obj.get("name") or "").strip():
            objs.append((obj, ra, dec))
    if not objs:
        return
    tree = cKDTree(_unit_vectors([s["ra"] for s in stars], [s["dec"] for s in stars]))
    q = _unit_vectors([o[1] for o in objs], [o[2] for o in objs])
    d, j = tree.query(q, k=1, distance_upper_bound=_chord(MATCH_STAR_ARCSEC) * 1.0001)
    for (obj, _ra, _dec), dist, idx in zip(objs, d, j):
        if not np.isfinite(dist) or idx >= len(stars):
            continue
        sep = math.degrees(2.0 * math.asin(min(1.0, dist / 2.0))) * 3600.0
        if sep > (MATCH_STAR_ARCSEC if _is_starlike(obj) else MATCH_OTHER_ARCSEC):
            continue
        stars[idx]["names"].append((sep, obj))
    for st in stars:
        # a SIMBAD or catalog name before WIMI's own "Gaia DR3 <id>" rows
        st["names"].sort(key=lambda p: (p[1].get("source") == "GaiaLocal", p[0]))


def attach_spectra(lib, stars: List[dict]) -> List[dict]:
    """Read each star's XP spectrum and derive what the page prints. Stars
    without a usable spectrum are dropped, and so are star results whose
    catalog V disagrees with the XP V by more than MAX_DMAG."""
    from setiastro.saspro.gaia_database import WL_GRID, spectrum_to_srgb
    from setiastro.saspro.gaia_xp_photometry import synth_jkc_matrix
    from setiastro.saspro.wimi import _ballesteros_teff, _spectral_class_from_teff

    out = []
    for st in stars:
        try:
            sp = lib.get_spectrum(st["sid"])
        except Exception:
            sp = None
        if sp is None or sp.flux is None:
            continue
        f = np.asarray(sp.flux, dtype=np.float64)
        if f.shape != WL_GRID.shape or not np.all(np.isfinite(f)) or f.max() <= 0:
            continue
        st["flux"] = f
        e = None if sp.flux_error is None else np.asarray(sp.flux_error, dtype=np.float64)
        st["err"] = e if e is not None and e.shape == f.shape else None
        out.append(st)
    if not out:
        return []

    try:
        rel = lib.release()            # None for a library mid-upgrade: DR3 terms
    except Exception:
        rel = None
    mags = synth_jkc_matrix(np.vstack([s["flux"] for s in out]), release=rel)
    for st, (B, V, R) in zip(out, mags):
        st["B"], st["V"], st["R"] = _num(B), _num(V), _num(R)
        bv = st["B"] - st["V"] if st["B"] is not None and st["V"] is not None else None
        st["bv"] = bv
        T = _ballesteros_teff(bv) if bv is not None else None
        st["teff"] = T
        st["cls"] = _spectral_class_from_teff(T) if T is not None else None
        rgb = spectrum_to_srgb(st["flux"])
        st["col"] = "#%02x%02x%02x" % tuple(int(round(float(c) * 255)) for c in rgb)
        st["peak"] = float(WL_GRID[int(np.argmax(st["flux"]))])
        # a star result far from the XP V is another (fainter) star near this one
        keep = []
        for sep, obj in st.get("names", []):
            v_cat = _num(obj.get("Vmag"))
            if (_is_starlike(obj) and v_cat is not None and v_cat != 0.0
                    and st["V"] is not None and abs(v_cat - st["V"]) > MAX_DMAG):
                continue
            keep.append((sep, obj))
        st["names"] = keep
    return out


def collect_stars(lib, wcs, width: int, height: int, results: Sequence[dict],
                  which: str = "results", limit: int = DEFAULT_MAX_STARS,
                  release_label: str = "Gaia DR3") -> List[dict]:
    """The stars for the page, brightest first and numbered 1..n. `which` is
    "results" (stars a search result names) or "brightest" (any library star)."""
    stars = field_stars(lib, wcs, width, height)
    name_stars(stars, results or [])
    if which == "results":
        stars = [s for s in stars if s["names"]]
    limit = max(1, int(limit))
    # spectra for some spares: a few named stars lose their name to the V check
    stars = attach_spectra(lib, stars[: limit + limit // 2 + 20])
    if which == "results":
        stars = [s for s in stars if s["names"]]
    stars = stars[:limit]
    for n, st in enumerate(stars, 1):
        st["n"] = n
        names = []
        for _sep, obj in st["names"]:
            nm = str(obj.get("name") or "").strip()
            if nm and nm not in names:
                names.append(nm)
        st["name"] = names[0] if names else f"{release_label} {st['sid']}"
        st["aka"] = names[1:7]
        st["result"] = st["names"][0][1] if st["names"] else None
        st["sep"] = st["names"][0][0] if st["names"] else None
    return stars


# ── images ─────────────────────────────────────────────────────────────────────

def qimage_to_rgb(qimg) -> np.ndarray:
    """A QImage as an (h, w, 3) uint8 array (a copy)."""
    from PyQt6.QtGui import QImage
    img = qimg.convertToFormat(QImage.Format.Format_RGB888)
    w, h, bpl = img.width(), img.height(), img.bytesPerLine()
    ptr = img.constBits()
    ptr.setsize(h * bpl)
    arr = np.frombuffer(ptr, dtype=np.uint8).reshape(h, bpl)[:, : w * 3]
    return arr.reshape(h, w, 3).copy()


def _jpeg_uri(arr: np.ndarray, quality: int) -> str:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(arr)).save(buf, "JPEG", quality=quality, subsampling=0)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def cutout(rgb: np.ndarray, x: float, y: float, size: int = CUTOUT_PX) -> np.ndarray:
    """size x size pixels centred on (x, y); black where it leaves the image."""
    H, W = rgb.shape[:2]
    x0 = int(round(x)) - size // 2
    y0 = int(round(y)) - size // 2
    out = np.zeros((size, size, 3), dtype=np.uint8)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(W, x0 + size), min(H, y0 + size)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = rgb[sy0:sy1, sx0:sx1]
    return out


def _map_uri(rgb: np.ndarray) -> str:
    import cv2
    H, W = rgb.shape[:2]
    s = min(1.0, MAP_MAX_PX / float(max(H, W)))
    small = rgb if s >= 1.0 else cv2.resize(
        rgb, (max(1, int(round(W * s))), max(1, int(round(H * s)))), interpolation=cv2.INTER_AREA)
    return _jpeg_uri(small, 88)


# ── page ───────────────────────────────────────────────────────────────────────

def page_strings() -> Dict[str, str]:
    return {
        "title": _t("Star Spectra"),
        "sub_stars": _t("Stars: {0}"),
        "sort": _t("Sort"),
        "s_g": _t("Brightness"),
        "s_teff": _t("Temperature"),
        "s_bv": _t("Colour (B−V)"),
        "s_dist": _t("Distance"),
        "s_name": _t("Name"),
        "s_pos": _t("Position in the image"),
        "search": _t("Search names"),
        "size": _t("Size"),
        "zoom": _t("Zoom"),
        "lines": _t("Lines"),
        "lines_tip": _t("Mark Hβ, [O III], Hα, [S II] and the Ca II triplet on the spectra."),
        "marks": _t("Crosshairs"),
        "map": _t("Map"),
        "compare": _t("Compare ({0})"),
        "save_jpg": _t("Save JPG"),
        "save_png": _t("Save PNG"),
        "save_page": _t("Save Page"),
        "save_tip": _t("Saves the collage as shown: the same order, search, size, zoom, lines and "
                       "crosshairs, with the map when it is shown."),
        "rendering": _t("Rendering…"),
        "hint": _t("Click a star to open it; ☆ pins it for Compare. Hover a star to find it on "
                   "the map, or click a number on the map to find its star."),
        "empty": _t("No star matches the search."),
        "pin": _t("Pin for Compare"),
        "unpin": _t("Unpin"),
        "prev": _t("Previous star"),
        "next": _t("Next star"),
        "close": _t("Close"),
        "wl": _t("Wavelength (nm)"),
        "flux": _t("Flux (W m⁻² nm⁻¹)"),
        "flux_rel": _t("Relative flux"),
        "gaia_source": _t("Gaia source"),
        "other_names": _t("Other names"),
        "simbad_type": _t("Object type"),
        "sp_simbad": _t("Spectral type (catalog)"),
        "v_xp": _t("V (from XP)"),
        "bv_xp": _t("B−V (from XP)"),
        "vr_xp": _t("V−R (from XP)"),
        "teff": _t("Temperature"),
        "teff_note": _t("Estimated from the XP B−V colour (Ballesteros 2012) with no reddening "
                        "correction, so reddened stars read cooler. Above about 12,000 K, B−V "
                        "stops changing, so hotter stars only show as > 12,000 K."),
        "cls_est": _t("class ≈ {0}"),
        "parallax": _t("Parallax"),
        "distance": _t("Distance"),
        "ly": _t("{0} ly"),
        "radec": _t("RA, Dec"),
        "pos_image": _t("Position in the image"),
        "peak": _t("Spectrum peak"),
        "match": _t("Match"),
        "match_sep": _t("{0}″ from the search result"),
        "xp_colour": _t("Gaia XP colour"),
        "xp_colour_tip": _t("The colour the XP spectrum has to the eye (CIE 1931, sRGB, brightness "
                            "removed), to compare with the star in the image."),
        "simbad": _t("Open in SIMBAD"),
        "norm": _t("Scale"),
        "norm_peak": _t("Peak = 1"),
        "norm_550": _t("1 at 550 nm"),
        "norm_phys": _t("Flux"),
        "clear": _t("Clear"),
        "credit": _t("Spectra: ESA/Gaia/DPAC, {0} XP sampled spectra. Temperatures are estimates "
                     "from the XP colours."),
        "made": _t("Made with Seti Astro Suite Pro · www.setiastro.com"),
    }


def _star_json(st: dict, rgb: np.ndarray, simbad_host: str, release_label: str) -> dict:
    f = st["flux"]
    k = float(f.max())
    fi = np.rint(f / k * 10000.0).astype(np.int64).tolist()
    e = st.get("err")
    ei = None
    if e is not None:
        ei = np.rint(np.nan_to_num(e, nan=0.0, posinf=0.0, neginf=0.0) / k * 10000.0)
        ei = np.clip(ei, 0, 10_000_000).astype(np.int64).tolist()
    res = st.get("result") or {}
    plx = _num(res.get("parallax_mas"))
    plx = plx if plx is not None and plx > 0 else None
    sp = str(res.get("spectral_type") or "").strip()
    if sp.upper() in ("N/A", "NONE", "--", "-"):
        sp = ""
    typ = str(res.get("long_type") or "").strip()
    if typ.upper() == "N/A":
        typ = ""
    named = bool(st.get("names"))
    ident = st["name"] if named else (f"Gaia DR3 {st['sid']}" if release_label == "Gaia DR3" else "")
    url = ""
    if ident and simbad_host:
        url = (f"https://{simbad_host}/simbad/sim-basic?Ident={quote(ident)}"
               "&submit=SIMBAD+search")
    return {
        "n": st["n"], "name": st["name"], "aka": st.get("aka") or [],
        "sid": str(st["sid"]),
        "ra": _r(st["ra"], 6), "dec": _r(st["dec"], 6),
        "x": _r(st["x"], 1), "y": _r(st["y"], 1),
        "G": _r(st.get("G"), 3), "B": _r(st.get("B"), 3), "V": _r(st.get("V"), 3),
        "R": _r(st.get("R"), 3), "bv": _r(st.get("bv"), 3),
        "teff": _r(st.get("teff"), 0), "cls": st.get("cls"),
        "sp": sp, "type": typ,
        "plx": _r(plx, 4), "ly": _r(3261.5638 / plx, 1) if plx else None,
        "sep": _r(st.get("sep"), 2),
        "col": st["col"], "peak": _r(st["peak"], 0),
        "k": float(f"{k:.6e}"), "f": fi, "e": ei,
        "img": _jpeg_uri(cutout(rgb, st["x"], st["y"]), 95),
        "url": url,
    }


def build_page(stars: List[dict], rgb: np.ndarray, *, image_name: str = "",
               release_label: str = "Gaia DR3", pixscale: Optional[float] = None,
               simbad_host: str = "simbad.cds.unistra.fr") -> str:
    """The self-contained HTML page for `stars` (from collect_stars), with
    cutouts and the map taken from `rgb`, the image as WIMI shows it."""
    from setiastro.saspro.gaia_database import WL_GRID
    H, W = rgb.shape[:2]
    base = re.sub(r"[^\w\-]+", "_", re.sub(r"\.[A-Za-z0-9]{1,5}$", "", image_name or "image")).strip("_")
    meta = {
        "image": image_name or "", "base": base or "image",
        "w": int(W), "h": int(H), "cut": CUTOUT_PX,
        "release": release_label, "made": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "scale": _r(pixscale, 4),
        "wl0": float(WL_GRID[0]), "dwl": float(WL_GRID[1] - WL_GRID[0]), "nwl": int(WL_GRID.size),
        "map": _map_uri(rgb),
    }
    data = {"meta": meta, "s": page_strings(),
            "stars": [_star_json(st, rgb, simbad_host, release_label) for st in stars]}
    js = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    js = js.replace("</", "<\\/")
    title = page_strings()["title"] + (f" · {image_name}" if image_name else "")
    title = title.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    try:   # the UI language, so the browser picks the right CJK glyphs and hyphenation
        from setiastro.saspro.i18n import get_current_language
        lang = re.sub(r"[^A-Za-z\-]", "", str(get_current_language() or "en")) or "en"
    except Exception:
        lang = "en"
    rtl = ' dir="rtl"' if lang.split("-")[0].lower() in ("ar", "fa", "he", "ur") else ""
    return (_PAGE.replace('<html lang="en">', f'<html lang="{lang}"{rtl}>', 1)
            .replace("__TITLE__", title).replace("__DATA__", js))


# ── settings dialog ────────────────────────────────────────────────────────────

class StarSpectraDialog(QDialog):
    """Which stars, and how many. Remembered in QSettings."""

    _K_WHICH = "WIMI/star_spectra/which"
    _K_MAX = "WIMI/star_spectra/max"

    def __init__(self, parent=None, *, has_results: bool = True):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Star Spectra"))
        self.setMinimumWidth(420)
        lay = QVBoxLayout(self)
        intro = QLabel(self.tr(
            "Each star's cutout from this image beside its Gaia XP spectrum, on a page in your "
            "web browser. The page sorts and searches the stars, opens one full size, compares "
            "spectra, and saves the collage as a JPG or PNG."))
        intro.setWordWrap(True)
        lay.addWidget(intro)

        form = QFormLayout()
        self.which_cb = QComboBox()
        self.which_cb.addItem(self.tr("Stars in the search results"), "results")
        self.which_cb.addItem(self.tr("Brightest Gaia XP stars in the image"), "brightest")
        self.which_cb.setToolTip(self.tr(
            "Stars in the search results: the stars the search named that have an XP spectrum.\n"
            "Brightest: every star in the XP library inside the image, brightest first; those the "
            "search found still carry their names.\n"
            "The library holds stars down to about G 17 (G 15 in a Gaia DR3 library)."))
        self.max_spin = QSpinBox()
        self.max_spin.setRange(1, 500)
        self.max_spin.setToolTip(self.tr("The brightest stars are kept when there are more."))
        form.addRow(self.tr("Stars:"), self.which_cb)
        form.addRow(self.tr("At most:"), self.max_spin)
        lay.addLayout(form)

        s = QSettings()
        which = str(s.value(self._K_WHICH, "results") or "results")
        try:
            n = int(s.value(self._K_MAX, DEFAULT_MAX_STARS))
        except (TypeError, ValueError):
            n = DEFAULT_MAX_STARS
        self.max_spin.setValue(min(500, max(1, n)))
        if not has_results:
            item = self.which_cb.model().item(0)
            item.setEnabled(False)
            item.setToolTip(self.tr("Run Search first."))
            which = "brightest"
        self.which_cb.setCurrentIndex(max(0, self.which_cb.findData(which)))

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                              | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText(self.tr("Open Page"))
        bb.button(QDialogButtonBox.StandardButton.Cancel).setText(self.tr("Cancel"))   # no qtbase .qm is loaded
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def _accept(self):
        s = QSettings()
        if self.which_cb.model().item(0).isEnabled():
            s.setValue(self._K_WHICH, self.which_cb.currentData())
        s.setValue(self._K_MAX, int(self.max_spin.value()))
        self.accept()

    def choice(self):
        return str(self.which_cb.currentData()), int(self.max_spin.value())


# ── the page template ──────────────────────────────────────────────────────────
# Plain JS and canvas, no libraries, no network: one file that can be mailed.

_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
:root{--cut:128px;--zoom:1;--bg:#0b0d12;--card:#141821;--line:#262c38;--txt:#e6e9ef;--dim:#8b93a3;--acc:#5ec8ff}
*{box-sizing:border-box}
html,body{margin:0;background:var(--bg);color:var(--txt);font:14px/1.4 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
body.noscroll{overflow:hidden}
header{position:sticky;top:0;z-index:5;background:rgba(11,13,18,.95);border-bottom:1px solid var(--line);padding:10px 18px;display:flex;flex-wrap:wrap;gap:8px 18px;align-items:center}
h1{font-size:20px;margin:0;font-weight:650}
.sub{color:var(--dim);font-size:12.5px}
.ctl{display:flex;flex-wrap:wrap;gap:8px 12px;align-items:center;margin-left:auto}
.ctl label{color:var(--dim);font-size:12.5px;display:flex;gap:6px;align-items:center;white-space:nowrap}
select,input[type=search]{background:#10141b;color:var(--txt);border:1px solid var(--line);border-radius:6px;padding:5px 8px;font:inherit;font-size:13px}
input[type=search]{width:150px}
input[type=range]{width:90px;accent-color:var(--acc)}
input[type=checkbox]{accent-color:var(--acc)}
button{background:#1a2230;color:var(--txt);border:1px solid #2d3a4f;border-radius:6px;padding:6px 11px;font:inherit;font-size:13px;cursor:pointer;white-space:nowrap}
button:hover:not(:disabled){border-color:var(--acc)}
button.on{background:#173247;border-color:#2b6a92}
button.primary{background:#14324a;border-color:#2b6a92}
button:disabled{opacity:.45;cursor:default}
#mapwrap{padding:14px 18px 0}
.map{position:relative;display:inline-block;max-width:100%;vertical-align:top}
.map img{display:block;max-width:100%;max-height:46vh;border-radius:8px;border:1px solid var(--line)}
.map svg{position:absolute;inset:0;width:100%;height:100%;overflow:visible;direction:ltr}
.mk circle{fill:none;stroke:rgba(94,200,255,.85);stroke-width:1.4px;vector-effect:non-scaling-stroke}
.mk text{fill:#e9f6ff;paint-order:stroke;stroke:rgba(0,0,0,.85);stroke-width:3px;vector-effect:non-scaling-stroke;font-family:system-ui,sans-serif;cursor:pointer}
.mk{cursor:pointer}
.mk.hot circle{stroke:#ffd166;stroke-width:3px}
.mk.hot text{fill:#ffd166}
.mk.off{opacity:.18}
.hint{color:var(--dim);font-size:12.5px;margin-top:6px}
main{display:flex;flex-wrap:wrap;gap:14px;padding:16px 18px 24px;align-items:flex-start}
.card{display:inline-flex;flex-direction:column;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px;cursor:pointer;transition:border-color .12s}
.card:hover,.card.hot{border-color:var(--acc)}
.card.flash{animation:flash 1.2s}
@keyframes flash{0%,40%{border-color:#ffd166;box-shadow:0 0 0 3px rgba(255,209,102,.35)}100%{box-shadow:none}}
.row{display:flex;gap:10px}
.cut{width:var(--cut);height:var(--cut);border-radius:6px;overflow:hidden;position:relative;background:#000;flex:none}
.cut img{position:absolute;width:calc(var(--cut) * var(--zoom));height:calc(var(--cut) * var(--zoom));left:calc(var(--cut) * (1 - var(--zoom)) / 2);top:calc(var(--cut) * (1 - var(--zoom)) / 2);image-rendering:auto}
.ret{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
.ret path{stroke:rgba(94,200,255,.7);stroke-width:1.2px;vector-effect:non-scaling-stroke;fill:none}
body.nomarks .ret{display:none}
.num{position:absolute;top:5px;left:5px;background:rgba(0,0,0,.62);font-size:11px;padding:0 6px;border-radius:9px;color:#d6ecff}
canvas.spec{display:block;border-radius:6px;background:#0e1118}
.cap{width:0;min-width:100%;display:flex;align-items:center;gap:8px;margin-top:8px}
.sw{width:14px;height:14px;border-radius:50%;flex:none;box-shadow:0 0 0 1px rgba(255,255,255,.25)}
.names{min-width:0;flex:1}
.nm{font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.meta{color:var(--dim);font-size:12px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.pin{background:none;border:none;color:#7f8898;font-size:18px;padding:0 2px;line-height:1}
.pin.on{color:#ffd166}
.empty{color:var(--dim);padding:30px 18px}
footer{color:#6f7787;font-size:12px;padding:6px 18px 26px}
.ov{position:fixed;inset:0;z-index:20;background:rgba(3,5,9,.82);display:flex;align-items:center;justify-content:center;padding:24px}
.ov[hidden]{display:none}
.panel{background:#11151d;border:1px solid #2a3242;border-radius:12px;width:min(1180px,100%);max-height:100%;overflow:auto;padding:16px 18px}
.phead{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:12px}
.phead h2{font-size:19px;margin:0}
.phead .dim{color:var(--dim);font-size:13px}
.sp{flex:1}
.pbody{display:flex;gap:18px;flex-wrap:wrap}
.left{flex:none;width:300px}
.big{width:300px;height:300px;position:relative;border-radius:8px;overflow:hidden;background:#000}
.big img{position:absolute;width:calc(300px * var(--zoom));height:calc(300px * var(--zoom));left:calc(300px * (1 - var(--zoom)) / 2);top:calc(300px * (1 - var(--zoom)) / 2)}
.swrow{display:flex;align-items:center;gap:10px;margin-top:10px;color:var(--dim);font-size:13px}
.swrow .sw{width:30px;height:30px}
.right{flex:1;min-width:320px}
#dspec,#cspec{width:100%;height:330px;display:block;border-radius:8px;background:#0e1118}
table{border-collapse:collapse;margin-top:12px;font-size:13px;width:100%}
td{padding:3px 10px 3px 0;vertical-align:top}
td:first-child{color:var(--dim);white-space:nowrap;width:1%}
[dir=rtl] td{padding:3px 0 3px 10px;text-align:right}
a{color:var(--acc)}
.legend{display:flex;flex-wrap:wrap;gap:6px 14px;margin-top:10px;font-size:13px}
.legend span{display:inline-flex;align-items:center;gap:6px;cursor:pointer}
.legend i{width:16px;height:3px;border-radius:2px;display:inline-block}
</style>
</head>
<body>
<header>
  <div><h1 id="h1"></h1><div class="sub" id="sub"></div></div>
  <div class="ctl">
    <label><span id="l_sort"></span><select id="sort"></select></label>
    <input type="search" id="q">
    <label><span id="l_size"></span><input type="range" id="size" min="80" max="220" step="4" value="128"></label>
    <label><span id="l_zoom"></span><input type="range" id="zoom" min="1" max="4" step="0.25" value="1"></label>
    <label><input type="checkbox" id="lines"><span id="l_lines"></span></label>
    <label><input type="checkbox" id="marks" checked><span id="l_marks"></span></label>
    <button id="bmap" class="on"></button>
    <button id="bcmp" disabled></button>
    <button id="bjpg" class="primary"></button>
    <button id="bpng"></button>
    <button id="bpage"></button>
  </div>
</header>
<div id="mapwrap"><div class="map"><img id="mapimg" alt=""><svg id="mapsvg" xmlns="http://www.w3.org/2000/svg"></svg></div><div class="hint" id="hint"></div></div>
<main id="grid"></main>
<div id="empty" class="empty" hidden></div>
<footer id="foot"></footer>
<div id="ov" class="ov" hidden><div class="panel">
  <div class="phead"><span class="sw" id="dsw0"></span><h2 id="dname"></h2><span class="dim" id="daka"></span><span class="sp"></span>
    <button id="dpin"></button><button id="dprev">‹</button><button id="dnext">›</button><button id="dclose">✕</button></div>
  <div class="pbody">
    <div class="left"><div class="big"><img id="dimg" alt=""><svg class="ret" viewBox="0 0 100 100" preserveAspectRatio="none"><path d="M50 22V40M50 60V78M22 50H40M60 50H78"/></svg></div>
      <div class="swrow"><span class="sw" id="dsw"></span><span id="dswl"></span></div></div>
    <div class="right"><canvas id="dspec"></canvas><table id="dinfo"></table></div>
  </div></div></div>
<div id="cv" class="ov" hidden><div class="panel">
  <div class="phead"><h2 id="ctitle"></h2><span class="sp"></span>
    <label class="dim"><span id="l_norm"></span> <select id="cnorm"></select></label>
    <button id="cclear"></button><button id="cclose">✕</button></div>
  <canvas id="cspec"></canvas><div class="legend" id="clegend"></div></div></div>
<script id="data" type="application/json">__DATA__</script>
<script>
"use strict";
const SRC = "<!DOCTYPE html>\n" + document.documentElement.outerHTML;   // Save Page: the page as it arrived
const D = JSON.parse(document.getElementById("data").textContent);
const M = D.meta, S = D.s, ST = D.stars;
const $ = id => document.getElementById(id);
const fmt = (s, ...a) => String(s).replace(/\{(\d+)\}/g, (m, i) => (a[+i] === undefined ? "" : a[+i]));
const NF0 = new Intl.NumberFormat(undefined, {maximumFractionDigits: 0});
const WL = Array.from({length: M.nwl}, (_, i) => M.wl0 + i * M.dwl);
const WL0 = WL[0], WL1 = WL[WL.length - 1];
const LINES = [[486.1, "Hβ"], [500.7, "[O III]"], [656.3, "Hα"], [671.6, "[S II]"], [849.8, ""], [854.2, "Ca II"], [866.2, ""]];
const CMP = ["#5ec8ff", "#ffb454", "#7ee787", "#ff7b9c", "#c792ea", "#f2e05e", "#56d4bc", "#ff9e64", "#9fb8ff", "#e6e6e6"];
const DPR = Math.max(1, Math.min(3, window.devicePixelRatio || 1));
const FONT = 'system-ui,-apple-system,"Segoe UI",Roboto,sans-serif';
const RTL = document.documentElement.dir === "rtl";   // Arabic UI
const iso = p => (RTL ? p.map(x => "\u2068" + x + "\u2069") : p);   // each item keeps its own direction
const SVGNS = "http://www.w3.org/2000/svg";

for (const s of ST) {
  s.F = Float32Array.from(s.f, v => v / 10000);
  s.E = s.e ? Float32Array.from(s.e, v => v / 10000) : null;
  s.pin = false;
  s.im = new Image(); s.im.src = s.img;
  s.key = [s.name, ...(s.aka || []), s.sid, s.sp || "", s.type || ""].join(" ").toLowerCase();
}

// ── colour of light ───────────────────────────────────────────────────────────
function wlColor(l) {                 // visible: Bruton's approximation; UV and IR: dim tints
  if (l < 380) return [72, 40, 118];
  if (l > 750) { const t = Math.min(1, (l - 750) / 270); return [Math.round(122 - 62 * t), Math.round(24 + 14 * t), Math.round(26 + 18 * t)]; }
  let r = 0, g = 0, b = 0;
  if (l < 440) { r = (440 - l) / 60; b = 1; }
  else if (l < 490) { g = (l - 440) / 50; b = 1; }
  else if (l < 510) { g = 1; b = (510 - l) / 20; }
  else if (l < 580) { r = (l - 510) / 70; g = 1; }
  else if (l < 645) { r = 1; g = (645 - l) / 65; }
  else { r = 1; }
  let f = 1;
  if (l < 420) f = 0.35 + 0.65 * (l - 380) / 40;
  else if (l > 700) f = 0.35 + 0.65 * (750 - l) / 50;
  const c = v => Math.round(255 * Math.pow(Math.max(0, v * f), 0.8));
  return [c(r), c(g), c(b)];
}
function rainbow(ctx, x0, x1, alpha) {
  const g = ctx.createLinearGradient(x0, 0, x1, 0);
  for (let l = WL0; l <= WL1 + 0.01; l += 6) {
    const [r, gg, b] = wlColor(l);
    g.addColorStop(Math.min(1, (l - WL0) / (WL1 - WL0)), `rgba(${r},${gg},${b},${alpha})`);
  }
  return g;
}
const SUP = {"-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹"};
const sup = n => String(n).split("").map(c => SUP[c] || c).join("");
function niceStep(range, n) {
  const raw = range / n, p = Math.pow(10, Math.floor(Math.log10(raw))), m = raw / p;
  return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p;
}

// ── one spectrum plot ─────────────────────────────────────────────────────────
// series: [{s, color}]; o: {mode: "peak"|"550"|"phys", fill, err, lines, axes, ticks, hover}
function drawSpec(ctx, w, h, series, o) {
  ctx.save();
  const P = o.axes ? {l: 66, r: 16, t: 24, b: 42} : {l: 3, r: 3, t: 6, b: o.ticks ? Math.max(13, Math.round(h * 0.11)) : 3};
  const pw = w - P.l - P.r, ph = h - P.t - P.b;
  const X = l => P.l + (l - WL0) / (WL1 - WL0) * pw;
  const i550 = Math.round((550 - WL0) / M.dwl);
  const sc = series.map(({s}) => o.mode === "phys" ? s.k : o.mode === "550" ? (s.F[i550] > 0 ? 1 / s.F[i550] : 1) : 1);
  let ymax = 0;
  series.forEach(({s}, j) => { for (let i = 0; i < s.F.length; i++) ymax = Math.max(ymax, s.F[i] * sc[j]); });
  ymax = ymax > 0 ? ymax * 1.07 : 1;
  const Y = v => P.t + ph - Math.max(-0.01, Math.min(1.03, v / ymax)) * ph;
  const tickPx = Math.max(9, Math.round((o.axes ? 12 : h * 0.075)));
  ctx.lineWidth = 1;
  // grid
  ctx.strokeStyle = "rgba(255,255,255,0.07)";
  for (let l = 400; l <= 1000; l += 100) { const x = Math.round(X(l)) + 0.5; ctx.beginPath(); ctx.moveTo(x, P.t); ctx.lineTo(x, P.t + ph); ctx.stroke(); }
  // axes, y ticks
  let expo = 0;
  if (o.axes) {
    const step = niceStep(ymax, 4);
    if (o.mode === "phys") expo = Math.floor(Math.log10(step));
    ctx.font = `${tickPx}px ${FONT}`; ctx.fillStyle = "#9aa3b2"; ctx.textAlign = "right"; ctx.textBaseline = "middle";
    const dp = Math.max(0, -Math.floor(Math.log10(step / Math.pow(10, expo)) + 1e-9));
    for (let v = 0; v <= ymax + 1e-30; v += step) {
      const y = Math.round(Y(v)) + 0.5;
      ctx.strokeStyle = "rgba(255,255,255,0.07)"; ctx.beginPath(); ctx.moveTo(P.l, y); ctx.lineTo(P.l + pw, y); ctx.stroke();
      ctx.fillText((v / Math.pow(10, expo)).toFixed(Math.min(3, dp)), P.l - 8, y);
    }
    ctx.textAlign = "center"; ctx.textBaseline = "top";
    for (let l = 400; l <= 1000; l += 100) ctx.fillText(String(l), X(l), P.t + ph + 6);
    ctx.fillText(S.wl, P.l + pw / 2, P.t + ph + 22);
    ctx.save(); ctx.translate(14, P.t + ph / 2); ctx.rotate(-Math.PI / 2); ctx.textBaseline = "middle";
    ctx.fillText(o.mode === "phys" ? S.flux + (expo ? `  ×10${sup(expo)}` : "") : S.flux_rel, 0, 0);
    ctx.restore();
    ctx.strokeStyle = "rgba(255,255,255,0.22)"; ctx.strokeRect(P.l + 0.5, P.t + 0.5, pw, ph);
  } else if (o.ticks) {
    ctx.font = `${tickPx}px ${FONT}`; ctx.fillStyle = "#6f7787"; ctx.textAlign = "center"; ctx.textBaseline = "bottom";
    for (const l of [400, 600, 800, 1000]) ctx.fillText(String(l), Math.min(w - 12, X(l)), h - 1);
  }
  // lines
  if (o.lines) {
    ctx.save(); ctx.setLineDash([3, 3]); ctx.strokeStyle = "rgba(255,255,255,0.32)";
    ctx.font = `${Math.max(9, tickPx - 1)}px ${FONT}`; ctx.fillStyle = "#b9c2d0"; ctx.textAlign = "center"; ctx.textBaseline = "bottom";
    for (const [l, t] of LINES) {
      const x = Math.round(X(l)) + 0.5; ctx.beginPath(); ctx.moveTo(x, P.t); ctx.lineTo(x, P.t + ph); ctx.stroke();
      if (o.axes && t) ctx.fillText(t, x + (t === "[O III]" ? 14 : t === "Hβ" ? -8 : t === "[S II]" ? 14 : t === "Hα" ? -8 : 0), P.t - 4);
    }
    ctx.restore();
  }
  const path = (s, k, close) => {
    ctx.beginPath(); ctx.moveTo(X(WL[0]), close ? Y(0) : Y(s.F[0] * k));
    for (let i = 0; i < s.F.length; i++) ctx.lineTo(X(WL[i]), Y(s.F[i] * k));
    if (close) { ctx.lineTo(X(WL1), Y(0)); ctx.closePath(); }
  };
  if (o.fill && series.length === 1) {
    path(series[0].s, sc[0], true);
    ctx.fillStyle = rainbow(ctx, X(WL0), X(WL1), 0.88); ctx.fill();
  }
  if (o.err && series.length === 1 && series[0].s.E) {
    const s = series[0].s, k = sc[0];
    ctx.save(); ctx.beginPath(); ctx.rect(P.l, P.t, pw, ph); ctx.clip();
    ctx.beginPath();
    for (let i = 0; i < s.F.length; i++) ctx.lineTo(X(WL[i]), Y((s.F[i] + s.E[i]) * k));
    for (let i = s.F.length - 1; i >= 0; i--) ctx.lineTo(X(WL[i]), Y((s.F[i] - s.E[i]) * k));
    ctx.closePath(); ctx.fillStyle = "rgba(255,255,255,0.18)"; ctx.fill(); ctx.restore();
  }
  ctx.lineJoin = "round";
  series.forEach(({s, color}, j) => {
    path(s, sc[j], false);
    ctx.strokeStyle = color || "#f4f6fa"; ctx.lineWidth = o.axes ? 1.7 : Math.max(1.1, h / 110); ctx.stroke();
  });
  // hover readout
  if (o.hover >= 0 && series.length === 1) {
    const s = series[0].s, k = sc[0], i = o.hover, x = X(WL[i]), v = s.F[i] * k;
    ctx.strokeStyle = "rgba(255,209,102,.8)"; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x, P.t); ctx.lineTo(x, P.t + ph); ctx.stroke();
    ctx.fillStyle = "#ffd166"; ctx.beginPath(); ctx.arc(x, Y(v), 3.5, 0, Math.PI * 2); ctx.fill();
    let txt = `${WL[i]} nm   ` + (o.mode === "phys" ? `${v.toExponential(3)} W m⁻² nm⁻¹` : v.toFixed(3));
    if (s.E && s.F[i] > 0) txt += `   ± ${(100 * s.E[i] / s.F[i]).toFixed(1)} %`;
    ctx.font = `${tickPx + 1}px ${FONT}`; ctx.textAlign = "left"; ctx.textBaseline = "top";
    const tw = ctx.measureText(txt).width + 14;
    ctx.fillStyle = "rgba(10,12,18,.85)"; ctx.fillRect(P.l + 8, P.t + 8, tw, tickPx + 12);
    ctx.fillStyle = "#ffe7a8"; ctx.fillText(txt, P.l + 15, P.t + 14);
  }
  ctx.restore();
}

// ── text helpers ──────────────────────────────────────────────────────────────
function teffText(s) {
  if (s.teff == null) return "";
  if (s.teff > 12000) return `> ${NF0.format(12000)} K`;
  return `≈ ${NF0.format(Math.round(s.teff / 10) * 10)} K`;
}
function metaLine(s) {
  const p = [];
  if (s.G != null) p.push(`G ${s.G.toFixed(2)}`);
  if (s.sp) p.push(s.sp);
  const t = teffText(s); if (t) p.push(t);
  if (s.ly) p.push(fmt(S.ly, NF0.format(s.ly)));
  return iso(p).join(" · ");
}
function hms(ra) { let h = ra / 15, hh = Math.floor(h), m = (h - hh) * 60, mm = Math.floor(m), ss = (m - mm) * 60;
  if (ss >= 59.995) { ss = 0; mm++; } if (mm >= 60) { mm = 0; hh = (hh + 1) % 24; }
  return `${String(hh).padStart(2, "0")}h ${String(mm).padStart(2, "0")}m ${ss.toFixed(2).padStart(5, "0")}s`; }
function dms(dec) { const sg = dec < 0 ? "−" : "+"; let d = Math.abs(dec), dd = Math.floor(d), m = (d - dd) * 60, mm = Math.floor(m), ss = (m - mm) * 60;
  if (ss >= 59.95) { ss = 0; mm++; } if (mm >= 60) { mm = 0; dd++; }
  return `${sg}${String(dd).padStart(2, "0")}° ${String(mm).padStart(2, "0")}′ ${ss.toFixed(1).padStart(4, "0")}″`; }
const subtitle = n => iso([M.image, fmt(S.sub_stars, n), `${M.release} XP`, M.made].filter(Boolean)).join("  ·  ");

// ── header ────────────────────────────────────────────────────────────────────
$("h1").textContent = S.title;
$("sub").textContent = subtitle(ST.length);
$("l_sort").textContent = S.sort; $("l_size").textContent = S.size; $("l_zoom").textContent = S.zoom;
$("l_lines").textContent = S.lines; $("lines").parentElement.title = S.lines_tip; $("l_marks").textContent = S.marks;
$("q").placeholder = S.search; $("bmap").textContent = S.map;
$("bjpg").textContent = S.save_jpg; $("bpng").textContent = S.save_png; $("bpage").textContent = S.save_page;
for (const id of ["bjpg", "bpng"]) $(id).title = S.save_tip;
$("hint").textContent = S.hint; $("empty").textContent = S.empty;
$("foot").textContent = fmt(S.credit, M.release) + "  " + S.made;
for (const [v, t] of [["g", S.s_g], ["teff", S.s_teff], ["bv", S.s_bv], ["dist", S.s_dist], ["name", S.s_name], ["pos", S.s_pos]]) {
  const op = document.createElement("option"); op.value = v; op.textContent = t; $("sort").appendChild(op);
}
for (const [v, t] of [["peak", S.norm_peak], ["550", S.norm_550], ["phys", S.norm_phys]]) {
  const op = document.createElement("option"); op.value = v; op.textContent = t; $("cnorm").appendChild(op);
}
$("l_norm").textContent = S.norm; $("cclear").textContent = S.clear; $("cclose").title = S.close;
$("dprev").title = S.prev; $("dnext").title = S.next; $("dclose").title = S.close;
$("dswl").textContent = S.xp_colour; $("dsw").title = S.xp_colour_tip; $("dswl").title = S.xp_colour_tip;

// ── map ───────────────────────────────────────────────────────────────────────
const mapImg = $("mapimg"); mapImg.src = M.map;
const svg = $("mapsvg");
svg.setAttribute("viewBox", `0 0 ${M.w} ${M.h}`); svg.setAttribute("preserveAspectRatio", "none");
const MR = Math.max(M.w, M.h) / 115;
const markers = ST.map((s, i) => {
  const g = document.createElementNS(SVGNS, "g"); g.setAttribute("class", "mk");
  const c = document.createElementNS(SVGNS, "circle");
  c.setAttribute("cx", s.x); c.setAttribute("cy", s.y); c.setAttribute("r", MR);
  const t = document.createElementNS(SVGNS, "text");
  t.setAttribute("x", s.x + MR * 1.15); t.setAttribute("y", s.y - MR * 0.95); t.setAttribute("font-size", MR * 1.55);
  t.textContent = s.n;
  const ti = document.createElementNS(SVGNS, "title"); ti.textContent = `${s.n}. ${s.name}`;
  g.append(c, t, ti); svg.appendChild(g);
  g.addEventListener("mouseenter", () => { g.classList.add("hot"); cards[i].classList.add("hot"); });
  g.addEventListener("mouseleave", () => { g.classList.remove("hot"); cards[i].classList.remove("hot"); });
  g.addEventListener("click", () => {
    if (cards[i].hidden) return;
    cards[i].scrollIntoView({block: "center", behavior: "smooth"});
    cards[i].classList.remove("flash"); void cards[i].offsetWidth; cards[i].classList.add("flash");
  });
  g.addEventListener("dblclick", () => openDetail(i));
  return g;
});
$("bmap").addEventListener("click", () => {
  const on = !$("bmap").classList.contains("on");
  $("bmap").classList.toggle("on", on); $("mapwrap").hidden = !on;
});

// ── cards ─────────────────────────────────────────────────────────────────────
const grid = $("grid");
const cards = ST.map((s, i) => {
  const c = document.createElement("div"); c.className = "card";
  c.innerHTML = '<div class="row"><div class="cut"><img alt=""><svg class="ret" viewBox="0 0 100 100" preserveAspectRatio="none">' +
    '<path d="M50 20V38M50 62V80M20 50H38M62 50H80"/></svg><span class="num"></span></div><canvas class="spec"></canvas></div>' +
    '<div class="cap"><span class="sw"></span><div class="names"><div class="nm"></div><div class="meta"></div></div><button class="pin"></button></div>';
  c.querySelector("img").src = s.img;
  c.querySelector(".num").textContent = s.n;
  c.querySelector(".sw").style.background = s.col;
  c.querySelector(".sw").title = S.xp_colour;
  c.querySelector(".nm").textContent = s.name;
  c.querySelector(".nm").title = [s.name, ...(s.aka || [])].join("\n");
  c.querySelector(".meta").textContent = metaLine(s);
  const pb = c.querySelector(".pin");
  pb.textContent = "☆"; pb.title = S.pin;
  pb.addEventListener("click", e => { e.stopPropagation(); togglePin(i); });
  c.addEventListener("click", () => openDetail(i));
  c.addEventListener("mouseenter", () => markers[i].classList.add("hot"));
  c.addEventListener("mouseleave", () => markers[i].classList.remove("hot"));
  grid.appendChild(c);
  return c;
});
function drawCards() {
  const cut = +$("size").value, sw = Math.round(cut * 1.9), sh = cut;
  document.documentElement.style.setProperty("--cut", cut + "px");
  const lines = $("lines").checked;
  cards.forEach((c, i) => {
    const cv = c.querySelector("canvas");
    cv.style.width = sw + "px"; cv.style.height = sh + "px";
    cv.width = Math.round(sw * DPR); cv.height = Math.round(sh * DPR);
    const ctx = cv.getContext("2d"); ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
    drawSpec(ctx, sw, sh, [{s: ST[i]}], {mode: "peak", fill: true, lines, ticks: true, hover: -1});
  });
}
let drawTimer = 0;
const drawSoon = () => { clearTimeout(drawTimer); drawTimer = setTimeout(drawCards, 60); };
$("size").addEventListener("input", () => { document.documentElement.style.setProperty("--cut", $("size").value + "px"); drawSoon(); });
$("zoom").addEventListener("input", () => document.documentElement.style.setProperty("--zoom", $("zoom").value));
$("lines").addEventListener("change", () => { drawCards(); if (cur >= 0) drawDetail(-1); if (!$("cv").hidden) renderCompare(); });
$("marks").addEventListener("change", () => document.body.classList.toggle("nomarks", !$("marks").checked));

// ── sort and search ───────────────────────────────────────────────────────────
const order = ST.map((_, i) => i);
const shown = ST.map(() => true);
const cmpNum = (x, y) => { const nx = x == null || !isFinite(x), ny = y == null || !isFinite(y);
  return nx && ny ? 0 : nx ? 1 : ny ? -1 : x - y; };
const neg = v => (v == null ? null : -v);
const band = s => Math.floor(s.y / (M.h / 6));
const SORTS = {
  g: (a, b) => cmpNum(ST[a].G, ST[b].G),
  teff: (a, b) => cmpNum(neg(ST[a].teff), neg(ST[b].teff)),
  bv: (a, b) => cmpNum(ST[a].bv, ST[b].bv),
  dist: (a, b) => cmpNum(ST[a].ly, ST[b].ly),
  name: (a, b) => ST[a].name.localeCompare(ST[b].name, undefined, {numeric: true}),
  pos: (a, b) => cmpNum(band(ST[a]), band(ST[b])) || cmpNum(ST[a].x, ST[b].x),
};
function apply() {
  const q = $("q").value.trim().toLowerCase(), by = SORTS[$("sort").value] || SORTS.g;
  order.sort((a, b) => by(a, b) || ST[a].n - ST[b].n);
  let n = 0;
  for (const i of order) {
    shown[i] = !q || ST[i].key.includes(q);
    cards[i].hidden = !shown[i];
    markers[i].classList.toggle("off", !shown[i]);
    grid.appendChild(cards[i]);
    n += shown[i] ? 1 : 0;
  }
  $("empty").hidden = n > 0;
  $("sub").textContent = subtitle(n === ST.length ? ST.length : `${n} / ${ST.length}`);
}
$("sort").addEventListener("change", apply);
$("q").addEventListener("input", apply);

// ── pins and compare ──────────────────────────────────────────────────────────
function togglePin(i) {
  const s = ST[i]; s.pin = !s.pin;
  const pb = cards[i].querySelector(".pin");
  pb.textContent = s.pin ? "★" : "☆"; pb.classList.toggle("on", s.pin); pb.title = s.pin ? S.unpin : S.pin;
  const n = ST.filter(t => t.pin).length;
  $("bcmp").textContent = fmt(S.compare, n); $("bcmp").disabled = n === 0;
  if (cur === i) renderDetail();
  if (!$("cv").hidden) { if (n) renderCompare(); else closeCompare(); }
}
$("bcmp").textContent = fmt(S.compare, 0);
function sizeCanvas(cv) {
  const w = cv.clientWidth, h = cv.clientHeight;
  cv.width = Math.round(w * DPR); cv.height = Math.round(h * DPR);
  const ctx = cv.getContext("2d"); ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
  return [ctx, w, h];
}
function renderCompare() {
  const pins = ST.filter(s => s.pin);
  $("ctitle").textContent = fmt(S.compare, pins.length);
  const [ctx, w, h] = sizeCanvas($("cspec"));
  drawSpec(ctx, w, h, pins.map((s, j) => ({s, color: CMP[j % CMP.length]})),
           {mode: $("cnorm").value, lines: $("lines").checked, axes: true, hover: -1});
  const lg = $("clegend"); lg.textContent = "";
  pins.forEach((s, j) => {
    const sp = document.createElement("span"); const i = document.createElement("i");
    i.style.background = CMP[j % CMP.length]; sp.append(i, `${s.n}. ${s.name}  ✕`); sp.title = S.unpin;
    sp.addEventListener("click", () => togglePin(ST.indexOf(s)));
    lg.appendChild(sp);
  });
}
function openCompare() { $("cv").hidden = false; document.body.classList.add("noscroll"); renderCompare(); }
function closeCompare() { $("cv").hidden = true; if ($("ov").hidden) document.body.classList.remove("noscroll"); }
$("bcmp").addEventListener("click", openCompare);
$("cclose").addEventListener("click", closeCompare);
$("cnorm").addEventListener("change", renderCompare);
$("cclear").addEventListener("click", () => { ST.forEach((s, i) => { if (s.pin) togglePin(i); }); });
$("cv").addEventListener("click", e => { if (e.target === $("cv")) closeCompare(); });

// ── one star, full size ───────────────────────────────────────────────────────
let cur = -1;
function openDetail(i) { cur = i; $("ov").hidden = false; document.body.classList.add("noscroll"); renderDetail(); }
function closeDetail() { $("ov").hidden = true; cur = -1; if ($("cv").hidden) document.body.classList.remove("noscroll"); }
function stepDetail(d) {
  const v = order.filter(i => shown[i]); if (!v.length) return;
  const p = v.indexOf(cur);
  cur = v[((p < 0 ? 0 : p + d) % v.length + v.length) % v.length]; renderDetail();
}
function drawDetail(hover) {
  const [ctx, w, h] = sizeCanvas($("dspec"));
  drawSpec(ctx, w, h, [{s: ST[cur]}], {mode: "phys", fill: true, err: true, lines: true, axes: true, hover});
}
function renderDetail() {
  const s = ST[cur];
  $("dname").textContent = `${s.n}. ${s.name}`;
  $("daka").textContent = (s.aka || []).join(" · ");
  $("dimg").src = s.img; $("dsw").style.background = s.col; $("dsw0").style.background = s.col;
  $("dpin").textContent = s.pin ? "★ " + S.unpin : "☆ " + S.pin;
  const tb = $("dinfo"); tb.textContent = "";
  const add = (k, v, href, tip) => {
    if (v == null || v === "") return;
    const tr = document.createElement("tr"), a = document.createElement("td"), b = document.createElement("td");
    a.textContent = k; b.dir = "auto";   // numbers and Latin stay LTR on an RTL page (−0.295, 388 nm)
    if (href) { const l = document.createElement("a"); l.href = href; l.target = "_blank"; l.rel = "noopener"; l.textContent = v; b.appendChild(l); }
    else b.textContent = v;
    if (tip) tr.title = tip;
    tr.append(a, b); tb.appendChild(tr);
  };
  add(S.gaia_source, `${M.release} ${s.sid}`);
  add(S.other_names, (s.aka || []).join(", "));
  add(S.simbad_type, s.type);
  add(S.sp_simbad, s.sp);
  add("G", s.G != null ? s.G.toFixed(3) : null);
  add(S.v_xp, s.V != null ? s.V.toFixed(3) : null);
  add(S.bv_xp, s.bv != null ? s.bv.toFixed(3) : null);
  add(S.vr_xp, s.V != null && s.R != null ? (s.V - s.R).toFixed(3) : null);
  add(S.teff, teffText(s) + (s.cls ? `   (${fmt(S.cls_est, s.cls)})` : ""), null, S.teff_note);
  add(S.parallax, s.plx ? `${s.plx.toFixed(3)} mas` : null);
  add(S.distance, s.ly ? fmt(S.ly, NF0.format(s.ly)) : null);
  add(S.radec, `${hms(s.ra)}   ${dms(s.dec)}`);
  add(S.pos_image, `x ${NF0.format(s.x)}   y ${NF0.format(s.y)}`);
  add(S.peak, s.peak != null ? `${s.peak} nm` : null);
  add(S.match, s.sep != null ? fmt(S.match_sep, s.sep.toFixed(2)) : null);
  if (s.url) add("SIMBAD", S.simbad, s.url);
  drawDetail(-1);
}
$("dspec").addEventListener("mousemove", e => {
  if (cur < 0) return;
  const r = $("dspec").getBoundingClientRect(), pl = 66, pw = r.width - 66 - 16;
  const l = WL0 + (e.clientX - r.left - pl) / pw * (WL1 - WL0);
  drawDetail(l < WL0 || l > WL1 ? -1 : Math.round((l - WL0) / M.dwl));
});
$("dspec").addEventListener("mouseleave", () => { if (cur >= 0) drawDetail(-1); });
$("dclose").addEventListener("click", closeDetail);
$("dprev").addEventListener("click", () => stepDetail(-1));
$("dnext").addEventListener("click", () => stepDetail(1));
$("dpin").addEventListener("click", () => togglePin(cur));
$("ov").addEventListener("click", e => { if (e.target === $("ov")) closeDetail(); });
window.addEventListener("resize", () => { if (cur >= 0) drawDetail(-1); if (!$("cv").hidden) renderCompare(); });
document.addEventListener("keydown", e => {
  if (!$("cv").hidden && e.key === "Escape") { closeCompare(); return; }
  if (cur >= 0) {
    if (e.key === "Escape") closeDetail();
    else if (e.key === "ArrowRight") stepDetail(RTL ? -1 : 1);   // RTL: Next sits on the left
    else if (e.key === "ArrowLeft") stepDetail(RTL ? 1 : -1);
    return;
  }
  if (e.key === "/" && document.activeElement !== $("q")) { e.preventDefault(); $("q").focus(); }
});

// ── save ──────────────────────────────────────────────────────────────────────
function download(blob, name) {
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = name;
  document.body.appendChild(a); a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 2000);
}
function rrect(ctx, x, y, w, h, r) {
  ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
}
function fitText(ctx, t, maxW) {
  if (ctx.measureText(t).width <= maxW) return t;
  while (t.length > 1 && ctx.measureText(t + "…").width > maxW) t = t.slice(0, -1);
  return t + "…";
}
const loaded = im => (im.complete && im.naturalWidth) ? Promise.resolve() : new Promise(r => {
  im.addEventListener("load", r, {once: true}); im.addEventListener("error", r, {once: true}); });
async function exportImage(type) {
  const vis = order.filter(i => shown[i]);
  if (!vis.length) return;
  const btns = ["bjpg", "bpng", "bpage"].map($), label = $(type === "png" ? "bpng" : "bjpg").textContent;
  btns.forEach(b => b.disabled = true); $(type === "png" ? "bpng" : "bjpg").textContent = S.rendering;
  try {
    await Promise.all(vis.map(i => loaded(ST[i].im)));
    const withMap = $("bmap").classList.contains("on");
    if (withMap) await loaded(mapImg);
    const zoom = +$("zoom").value, lines = $("lines").checked, marks = $("marks").checked;
    const CUT = 200, SPW = 380, SPH = 200, IN = 14, GAP = 14, CAPH = 56, G2 = 18;
    const CW = IN * 2 + CUT + GAP + SPW, CH = IN * 2 + SPH + CAPH;
    const n = vis.length;
    let cols = Math.max(1, Math.min(8, Math.round(Math.sqrt(n * CH / CW * 1.7))));
    cols = Math.min(cols, n);
    const rows = Math.ceil(n / cols);
    const MG = 48, HEAD = 104, FOOT = 60;
    const W = MG * 2 + cols * CW + (cols - 1) * G2;
    let mapW = 0, mapH = 0;
    if (withMap) {
      mapW = Math.min(W - 2 * MG, Math.max(900, cols * CW * 0.75)); mapH = mapW * M.h / M.w;
      if (mapH > 1500) { mapH = 1500; mapW = mapH * M.w / M.h; }
    }
    const H = MG + HEAD + (mapH ? mapH + 30 : 0) + rows * CH + (rows - 1) * G2 + FOOT + MG / 2;
    const sc = Math.min(1, 30000 / W, 30000 / H, Math.sqrt(150e6 / (W * H)));
    const cv = document.createElement("canvas");
    cv.width = Math.floor(W * sc); cv.height = Math.floor(H * sc);
    const ctx = cv.getContext("2d"); ctx.scale(sc, sc);
    ctx.fillStyle = "#0b0d12"; ctx.fillRect(0, 0, W, H);
    ctx.textBaseline = "alphabetic"; ctx.textAlign = "left";
    ctx.fillStyle = "#e6e9ef"; ctx.font = `600 40px ${FONT}`; ctx.fillText(S.title, MG, MG + 38);
    ctx.fillStyle = "#8b93a3"; ctx.font = `20px ${FONT}`; ctx.fillText(subtitle(n), MG, MG + 74);
    let y0 = MG + HEAD;
    if (mapH) {
      const mx = MG + (W - 2 * MG - mapW) / 2, k = mapW / M.w, r = Math.max(9, Math.min(22, mapW / 90));
      ctx.drawImage(mapImg, mx, y0, mapW, mapH);
      ctx.strokeStyle = "#262c38"; ctx.lineWidth = 1; ctx.strokeRect(mx + 0.5, y0 + 0.5, mapW - 1, mapH - 1);
      ctx.font = `600 ${Math.round(r * 1.3)}px ${FONT}`; ctx.lineJoin = "round";
      for (const i of vis) {
        const s = ST[i], x = mx + s.x * k, y = y0 + s.y * k;
        ctx.strokeStyle = "rgba(94,200,255,.9)"; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.stroke();
        ctx.strokeStyle = "rgba(0,0,0,.85)"; ctx.lineWidth = 4; ctx.strokeText(String(s.n), x + r * 1.1, y - r * 0.9);
        ctx.fillStyle = "#e9f6ff"; ctx.fillText(String(s.n), x + r * 1.1, y - r * 0.9);
      }
      y0 += mapH + 30;
    }
    vis.forEach((i, j) => {
      const s = ST[i], x = MG + (j % cols) * (CW + G2), y = y0 + Math.floor(j / cols) * (CH + G2);
      ctx.fillStyle = "#141821"; rrect(ctx, x, y, CW, CH, 12); ctx.fill();
      ctx.strokeStyle = "#262c38"; ctx.lineWidth = 1; ctx.stroke();
      const cx = x + IN, cy = y + IN;
      ctx.save(); rrect(ctx, cx, cy, CUT, CUT, 8); ctx.clip(); ctx.fillStyle = "#000"; ctx.fillRect(cx, cy, CUT, CUT);
      const src = M.cut / zoom, off = (M.cut - src) / 2;
      ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high";
      ctx.drawImage(s.im, off, off, src, src, cx, cy, CUT, CUT);
      if (marks) {
        ctx.strokeStyle = "rgba(94,200,255,.75)"; ctx.lineWidth = 1.5; ctx.beginPath();
        const m = CUT / 2, a = CUT * 0.2, b = CUT * 0.38;
        ctx.moveTo(cx + m, cy + a); ctx.lineTo(cx + m, cy + b); ctx.moveTo(cx + m, cy + CUT - a); ctx.lineTo(cx + m, cy + CUT - b);
        ctx.moveTo(cx + a, cy + m); ctx.lineTo(cx + b, cy + m); ctx.moveTo(cx + CUT - a, cy + m); ctx.lineTo(cx + CUT - b, cy + m);
        ctx.stroke();
      }
      ctx.restore();
      ctx.font = `600 14px ${FONT}`; const nt = String(s.n), nw = ctx.measureText(nt).width + 14;
      ctx.fillStyle = "rgba(0,0,0,.62)"; rrect(ctx, cx + 6, cy + 6, nw, 20, 10); ctx.fill();
      ctx.fillStyle = "#d6ecff"; ctx.fillText(nt, cx + 13, cy + 21);
      const sx = cx + CUT + GAP;
      ctx.save(); ctx.translate(sx, cy); ctx.fillStyle = "#0e1118"; rrect(ctx, 0, 0, SPW, SPH, 8); ctx.fill();
      drawSpec(ctx, SPW, SPH, [{s}], {mode: "peak", fill: true, lines, ticks: true, hover: -1}); ctx.restore();
      const ty = cy + CUT + 12;
      ctx.fillStyle = s.col; ctx.beginPath(); ctx.arc(cx + 9, ty + 12, 9, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = "rgba(255,255,255,.3)"; ctx.lineWidth = 1; ctx.stroke();
      ctx.fillStyle = "#e6e9ef"; ctx.font = `600 19px ${FONT}`; ctx.fillText(fitText(ctx, s.name, CW - 2 * IN - 28), cx + 26, ty + 19);
      ctx.fillStyle = "#8b93a3"; ctx.font = `15px ${FONT}`; ctx.fillText(fitText(ctx, metaLine(s), CW - 2 * IN - 28), cx + 26, ty + 41);
    });
    ctx.fillStyle = "#6f7787"; ctx.font = `15px ${FONT}`;
    ctx.fillText(fmt(S.credit, M.release) + "   " + S.made, MG, H - MG / 2 - 14);
    const blob = await new Promise(res => cv.toBlob(res, type === "png" ? "image/png" : "image/jpeg", 0.93));
    if (blob) download(blob, `${M.base}_star_spectra.${type === "png" ? "png" : "jpg"}`);
  } finally {
    btns.forEach(b => b.disabled = false); $(type === "png" ? "bpng" : "bjpg").textContent = label;
  }
}
$("bjpg").addEventListener("click", () => exportImage("jpg"));
$("bpng").addEventListener("click", () => exportImage("png"));
$("bpage").addEventListener("click", () => download(new Blob([SRC], {type: "text/html"}), `${M.base}_star_spectra.html`));

apply();
drawCards();
</script>
</body>
</html>
"""
