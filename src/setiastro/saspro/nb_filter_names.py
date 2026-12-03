# src/setiastro/saspro/nb_filter_names.py
# SetiAstro Suite Pro — narrowband filter names
# Copyright (c) 2026 Franklin Marek / SetiAstro
"""Which emission lines a filter passes, read from its name.

One parser for the FILTER keyword (or, without one, a file name), shared by
the Stacking Suite's dual-band split and NBExtract's Filter type default.
It used to live inside StackingSuiteDialog, so NBExtract could not reach it.

classify_filter_name() returns one of
    'DUAL_HA_OIII', 'DUAL_SII_OIII', 'DUAL_SII_HB',
    'MONO_HA', 'MONO_SII', 'MONO_OIII', 'MONO_HB', 'UNKNOWN'.
The Stacking Suite adds its own fallback on top: with "Split dual-band"
ticked, an UNKNOWN name is treated as Ha/OIII.
"""
from __future__ import annotations

import os
import re
from typing import Optional

#: Header keywords that carry the filter name, in the order they are tried.
FILTER_KEYS = ("FILTER", "FILTER1", "HIERARCH INDI FILTER", "HIERARCH ESO INS FILT1 NAME")

#: Dual-band class -> NBExtract's Filter type entry.
DUAL_CLASS_PRESETS = {
    "DUAL_HA_OIII":  "Ha / OIII",
    "DUAL_SII_OIII": "SII / OIII",
    "DUAL_SII_HB":   "SII / Hβ",
}

# Common vendor names for Ha/OIII dual-band filters.
_VENDOR_ALIASES = (
    "lextreme", "lenhance", "lultimate",
    "nbz", "nbzu", "alpt", "alp",
    "duo-band", "duoband", "dual band", "dual-band", "dualband"
)

# Generic dual/duo/bicolour markers: assume Ha/OIII, as most OSC duals are.
_DUAL_MARKERS = (
    "dual", "duo", "2band", "2-band", "two band",
    "bicolor", "bi-color", "bicolour", "bi-colour",
    "dualnb", "dual-nb", "duo-nb", "duonb",
    "duo narrow", "dual narrow"
)

# Emission-line tokens (filter_name_recognized).
_LINE_TOKENS = (
    "ha", "halpha", "sii", "s2", "oiii", "o3", "hb", "hbeta",
    "sio3", "sioiii", "sihb",
)

# Words that hold a vendor or dual token by accident: "alpha" holds ALP-T's
# "alp" (so H-alpha read as a Ha/OIII dual), and "individual", "residual"
# and "gradual" hold "dual". They are blanked out before the vendor and dual
# checks only; the line checks still see them, so "H-alpha" is Ha.
_FALSE_FRIENDS = ("alpha", "individual", "residual", "gradual")


def norm_filter_key(s) -> str:
    """Lower case, Greek alpha/beta spelled out, only letters and digits left."""
    s = str(s or "").lower()
    s = s.replace("α", "a").replace("β", "b")
    return re.sub(r"[^a-z0-9]+", "", s)


def _vendor_key(k: str) -> str:
    """A normalized key with the false friends blanked out. The "|" keeps
    the letters on either side from joining into a new token."""
    for w in _FALSE_FRIENDS:
        k = k.replace(w, "|")
    return k


def classify_filter_name(name) -> str:
    """The lines a filter name says it passes (see the module docstring)."""
    k = norm_filter_key(name)
    kv = _vendor_key(k)
    comps = set()

    # explicit component tokens
    if "ha"    in k or "halpha" in k: comps.add("ha")
    if "sii"   in k or "s2"     in k: comps.add("sii")
    if "oiii"  in k or "o3"     in k: comps.add("oiii")
    if "hb"    in k or "hbeta"  in k: comps.add("hb")

    # SII written with a single i ("Si", "SiO3", "SiOiii", "SiHb"). Bare "si"
    # is too generic to match blindly (it appears in unrelated words), so we
    # only treat it as SII when it forms a recognizable dual-band pairing
    # with OIII/Hb, or is the leading token of the name. Real narrowband
    # filters always pair SII with OIII or Hβ, so this stays specific.
    if "sii" not in k:  # don't double-handle the already-correct spelling
        if (re.search(r"si(?=o3|oiii|hb)", k)      # SiO3 / SiOiii / SiHb (anywhere)
                or re.match(r"si(?![a-z])", k)):   # leading "si" then digit/end
            comps.add("sii")

    if any(alias in kv for alias in _VENDOR_ALIASES):
        comps.update({"ha", "oiii"})
    if any(m in kv for m in _DUAL_MARKERS):
        comps.update({"ha", "oiii"})

    if {"ha", "oiii"}.issubset(comps):  return "DUAL_HA_OIII"
    if {"sii", "oiii"}.issubset(comps): return "DUAL_SII_OIII"
    if {"sii", "hb"}.issubset(comps):   return "DUAL_SII_HB"

    if comps == {"ha"}:   return "MONO_HA"
    if comps == {"sii"}:  return "MONO_SII"
    if comps == {"oiii"}: return "MONO_OIII"
    if comps == {"hb"}:   return "MONO_HB"
    return "UNKNOWN"


#: Broadband filter words -> channel (whole words only).
_BROADBAND_WORDS = {"r": "R", "red": "R", "g": "G", "green": "G", "b": "B", "blue": "B"}


def broadband_channel(name) -> Optional[str]:
    """'R', 'G' or 'B' when a filter name says it is that broadband filter,
    else None (luminance, UV/IR, a narrowband line, or no telling).

    Whole words only, so "Antlia V-Pro R" and "m33_B_crop" count while the
    letters inside a word ("ngc", "orion") never do. Only for names that
    carry no emission line: Continuum Subtract fills its R/G/B slots with it.
    """
    if classify_filter_name(name) != "UNKNOWN":
        return None
    words = [w for w in re.split(r"[^a-z0-9]+", str(name or "").lower()) if w]
    hits = {_BROADBAND_WORDS[w] for w in words if w in _BROADBAND_WORDS}
    return hits.pop() if len(hits) == 1 else None


def filter_name_recognized(name) -> bool:
    """True if the name carries any line, vendor or dual token at all. When
    False, a Ha/OIII class came only from the Stacking Suite's fallback."""
    k = norm_filter_key(name)
    if not k:
        return False
    if any(t in k for t in _LINE_TOKENS):
        return True
    kv = _vendor_key(k)
    return any(t in kv for t in _VENDOR_ALIASES + _DUAL_MARKERS)


def _card(h, key):
    """A card's value from a fits.Header, a plain dict or an XISF property
    dict (FITSKeywords: {key: [{'value': ...}]}); None when it is missing."""
    try:
        if isinstance(h, dict):
            fk = h.get("FITSKeywords")
            if isinstance(fk, dict):
                h = fk
            v = h.get(key)
            if v is None and key.startswith("HIERARCH "):
                v = h.get(key[len("HIERARCH "):])
            if isinstance(v, (list, tuple)):
                v = v[0] if v else None
            if isinstance(v, dict):
                v = v.get("value")
            return v
        if key in h:
            return h[key]
    except Exception:
        pass
    return None


def filter_name_from_header(h) -> Optional[str]:
    """The first non-empty filter keyword in a header, or None."""
    if h is None:
        return None
    for key in FILTER_KEYS:
        v = _card(h, key)
        if v is None:
            continue
        s = str(v).strip().strip("'").strip()
        if s:
            return s
    return None


def filter_name_from_metadata(meta) -> Optional[str]:
    """The filter keyword of a document's header, wherever it is kept
    (original_header, fits_header or header; see DocManager.save_document)."""
    if not isinstance(meta, dict):
        return None
    for k in ("original_header", "fits_header", "header"):
        name = filter_name_from_header(meta.get(k))
        if name:
            return name
    return None


def dual_preset_for_document(doc):
    """NBExtract's Filter type for a document, read the way the Stacking Suite
    reads a frame: the filter keyword, or the file name when there is none.

    Returns (preset, text it was read from, "keyword" | "file name"), or None
    when the name doesn't say which dual-band filter it is. A keyword that
    names something else (UV/IR, L, a mono Ha) is an answer too: the file
    name is only read when the header has no filter keyword at all.
    """
    meta = getattr(doc, "metadata", None)
    meta = meta if isinstance(meta, dict) else {}
    name = filter_name_from_metadata(meta)
    source = "keyword"
    if not name:
        path = str(meta.get("file_path") or "").split("::")[0]
        name = os.path.basename(path)
        if not name:
            try:
                dn = getattr(doc, "display_name", None)
                name = str(dn() if callable(dn) else (dn or ""))
            except Exception:
                name = ""
        source = "file name"
    if not name:
        return None
    preset = DUAL_CLASS_PRESETS.get(classify_filter_name(name))
    if preset is None:
        return None
    return preset, name, source
