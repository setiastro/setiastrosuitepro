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

filter_spelling_key() and filters_may_be_same() tell the Stacking Suite which
light groups are one filter: names that differ only in spelling (Ha, H-alpha,
Hydrogen; SII, S2) are grouped without asking, and names that may or may not
be one filter (Duo-Band next to HO or SO) are asked about.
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
    "sio3", "sioiii", "sihb", "hydrogen", "oxygen", "sulfur", "sulphur",
)

# Dual-band names that are the two lines' initials. Dwarf writes HO for its
# Ha/OIII filter (it wrote "Duo-Band" before) and SO for SII/OIII. Whole words
# only ("photo", "solar" and "Horsehead" hold the letters), or the whole name
# written with punctuation ("H-O", "S/O").
_INITIALS_DUALS = {"ho": ("ha", "oiii"), "so": ("sii", "oiii")}

# "Hydrogen" alone is Ha; "Hydrogen beta" is not.
_HYDROGEN_ALPHA = re.compile(r"hydrogen(?!b)")

#: Filter names as capture programs and filter makers write them, by line or
#: colour. A one-letter name counts only when it is the whole name ("H", "R"),
#: never as a word of a longer one: the L of "L-eXtreme" is not luminance.
#: Quick Stack matches masters to frames with it (quick_stack_worker.filter_key).
FILTER_WORDS = {
    "ha": ("ha", "halpha", "hα", "hydrogen", "hydrogenalpha", "h"),
    "hb": ("hb", "hbeta", "hβ", "hydrogenbeta"),
    "oiii": ("oiii", "o3", "oxygen", "oxygeniii", "o"),
    "sii": ("sii", "s2", "sulfur", "sulphur", "sulfurii", "sulphurii", "s"),
    "nii": ("nii", "n2"),
    "l": ("l", "lum", "luminance"),
    "r": ("r", "red"),
    "g": ("g", "green"),
    "b": ("b", "blue"),
}
_WORD_ALIAS = {a: k for k, names in FILTER_WORDS.items() for a in names}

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


def _plain_words(name) -> set:
    """The words of a name, lower case (letters and digits only)."""
    return set(re.findall(r"[a-z0-9]+", str(name or "").lower()))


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
    if "ha"    in k or "halpha" in k or _HYDROGEN_ALPHA.search(k): comps.add("ha")
    if "sii"   in k or "s2"     in k or "sulfur" in k or "sulphur" in k: comps.add("sii")
    if "oiii"  in k or "o3"     in k or "oxygen" in k: comps.add("oiii")
    if "hb"    in k or "hbeta"  in k or "hydrogenbeta" in k: comps.add("hb")
    for initials, lines in _INITIALS_DUALS.items():
        if k == initials or initials in _plain_words(name):
            comps.update(lines)

    # SII written with a single i ("Si", "SiO3", "SiOiii", "SiHb"). Bare "si"
    # is too generic to match blindly (it appears in unrelated words), so we
    # only treat it as SII when it forms a recognizable dual-band pairing
    # with OIII/Hb, or is the leading token of the name. Real narrowband
    # filters always pair SII with OIII or Hβ, so this stays specific.
    if "sii" not in k:  # don't double-handle the already-correct spelling
        if (re.search(r"si(?=o3|oiii|hb)", k)      # SiO3 / SiOiii / SiHb (anywhere)
                or re.match(r"si(?![a-z])", k)):   # leading "si" then digit/end
            comps.add("sii")

    # A vendor or "dual" word means Ha/OIII only when the name does not
    # already name SII or Hb ("SII/OIII Dual Band" is SII/OIII).
    if not comps & {"sii", "hb"}:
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
    if k in _INITIALS_DUALS or _plain_words(name) & set(_INITIALS_DUALS):
        return True
    kv = _vendor_key(k)
    return any(t in kv for t in _VENDOR_ALIASES + _DUAL_MARKERS)


# ---------------------------------------------------------------------------
# Which light groups are one filter
# ---------------------------------------------------------------------------

_BANDWIDTH = re.compile(r"(\d+(?:[.,]\d+)?)\s*nm")
_SPELL_WORD = re.compile(r"\d+(?:\.\d+)?nm|[0-9a-zα-ω]+")

# Words that say "dual-band" without saying which lines.
_GENERIC_DUAL_WORDS = {
    "duo", "dual", "band", "duoband", "dualband", "bicolor", "bicolour", "bi",
    "color", "colour", "2band", "two", "dualnb", "duonb", "nb", "narrowband",
    "narrow", "filter", "line", "lines",
}
# A word made of line names only: "ha", "oiii", "haoiii", "sio3", "ho", "so".
_LINES_ONLY = re.compile(r"(?:halpha|hbeta|hα|hβ|oiii|sii|nii|ha|hb|o3|s2|n2|si|h|o|s)+")
_LINE_PIECE = re.compile(r"halpha|hbeta|hα|hβ|oiii|sii|nii|ha|hb|o3|s2|n2|si")
_LINE_NAMES = {"ha", "hb", "oiii", "sii", "nii"}
_BANDWIDTH_WORD = re.compile(r"\d+(?:\.\d+)?nm")


def _line_pieces(w: str):
    """The lines a word written as their names run together stands for:
    "haoiii" and "hao3" -> ["ha", "oiii"], "sio3" -> ["sii", "oiii"], the
    initials "ho" and "so" too. None for any other word."""
    if w in _INITIALS_DUALS:
        return list(_INITIALS_DUALS[w])
    pieces = _LINE_PIECE.findall(w)
    if len(pieces) > 1 and "".join(pieces) == w:
        return ["sii" if p == "si" else _WORD_ALIAS.get(p, p) for p in pieces]
    return None


def _spelling_words(name) -> list:
    """The words of a filter name with every line or colour word written one
    way (FILTER_WORDS) and every bandwidth as "<n>nm": "H-alpha 7 nm" gives
    ["ha", "7nm"], "Sulfur II" ["sii"]. A word and the next one are read as
    one name when they make one ("H alpha", "S II", "O III"). A name of line
    names only lists them in one order, so Ha/OIII, OIII/Ha, HaO3 and HO all
    give ["ha", "oiii"]."""
    text = str(name or "").lower()
    text = _BANDWIDTH.sub(lambda m: " {0:g}nm ".format(float(m.group(1).replace(",", "."))), text)
    words = _SPELL_WORD.findall(text)
    if "".join(words) in _INITIALS_DUALS:          # "H-O", "S/O"
        words = ["".join(words)]
    out, i = [], 0
    while i < len(words):
        w = words[i]
        if i + 1 < len(words) and (w + words[i + 1]) in _WORD_ALIAS:
            out.append(_WORD_ALIAS[w + words[i + 1]])
            i += 2
            continue
        if w in _WORD_ALIAS and (len(w) > 1 or len(words) == 1):
            out.append(_WORD_ALIAS[w])
        else:
            out.extend(_line_pieces(w) or [w])
        i += 1
    if out and all(w in _LINE_NAMES or _BANDWIDTH_WORD.fullmatch(w) for w in out):
        out = sorted({w for w in out if w in _LINE_NAMES}) + [w for w in out if w not in _LINE_NAMES]
    return out


def filter_spelling_key(name) -> str:
    """Equal for two names of one filter written two ways: Ha, HA, H-alpha,
    Hα and Hydrogen; SII, S2 and Sulfur; OIII and O3; L, Lum and Luminance;
    "Ha 7nm" and "H-alpha 7 nm"; "Duo-Band" and "DUO BAND". The bandwidth and
    any maker's or product name stay in it, so "Ha 3nm" and "Ha 7nm", or
    "L-eXtreme" and "L-Ultimate", stay apart. "" for no name or "Unknown"."""
    key = "".join(_spelling_words(name))
    return "" if key in ("", "unknown") else key


def filter_bandwidths(name) -> tuple:
    """The bandwidths a name gives, in nm, sorted: "Ha 3nm" -> (3.0,)."""
    return tuple(sorted({float(m.group(1).replace(",", ".")) for m in _BANDWIDTH.finditer(str(name or "").lower())}))


def _describes_lines(name) -> bool:
    """True when a name says only which lines it passes (and maybe its
    bandwidth): Ha, "Ha 7nm", HO, Ha/OIII, Duo-Band. False for a maker's or
    product name (L-eXtreme, "Antlia Ha Pro", "Baader Ha"): two such names
    that differ are two filters."""
    words = _spelling_words(name)
    return bool(words) and all(
        _LINES_ONLY.fullmatch(w) or _BANDWIDTH_WORD.fullmatch(w) or w in _GENERIC_DUAL_WORDS
        for w in words)


def is_generic_dual(name) -> bool:
    """A dual-band name that doesn't say which lines it passes: Duo-Band,
    "Dual Band", Bicolor. classify_filter_name reads these as Ha/OIII, as most
    dual-band filters are, but SII/OIII and SII/Hβ duals exist too."""
    if not classify_filter_name(name).startswith("DUAL_"):
        return False
    words = _spelling_words(name)
    return bool(words) and all(
        w in _GENERIC_DUAL_WORDS or _BANDWIDTH_WORD.fullmatch(w) for w in words)


def filters_may_be_same(a, b) -> bool:
    """True when two filter names may or may not be one filter, so the user is
    asked: a dual-band name that doesn't say its lines next to any dual-band
    name (Duo-Band and HO, Duo-Band and SO), or two names for the same lines
    written differently where at least one says only the lines ("Ha" and
    "Baader Ha 7nm", "HO" and "Ha/OIII"). Never for names that differ only in
    spelling (they are one filter: filter_spelling_key), for different lines,
    for two product names, or for two different bandwidths."""
    ka, kb = filter_spelling_key(a), filter_spelling_key(b)
    if not ka or not kb or ka == kb:
        return False
    if not (_describes_lines(a) or _describes_lines(b)):
        return False
    ca, cb = classify_filter_name(a), classify_filter_name(b)
    if ca.startswith("DUAL_") and cb.startswith("DUAL_") and (is_generic_dual(a) or is_generic_dual(b)):
        return True
    if ca == "UNKNOWN" or ca != cb:
        return False
    ba, bb = filter_bandwidths(a), filter_bandwidths(b)
    return not (ba and bb and ba != bb)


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


# ---------------------------------------------------------------------------
# Which slot of a palette tool an open image belongs in
# ---------------------------------------------------------------------------
_TITLE_LINES = {
    "ha": ("halpha", "hydrogenalpha", "hydrogen", "ha"),
    "oiii": ("oxygeniii", "oxygen", "oiii", "o3"),
    "sii": ("sulphurii", "sulfurii", "sulphur", "sulfur", "sii", "s2"),
}
_TITLE_WORDS = {w: line for line, words in _TITLE_LINES.items() for w in words}
#: the line, then perhaps a bandwidth or a number: Ha, Ha7nm, OIII6, S2-3nm
_TITLE_WORD = re.compile(r"(%s)(?:\d+(?:nm)?)?" % "|".join(sorted(_TITLE_WORDS, key=len, reverse=True)))
#: a line glued to the end of the target's name: eagleha, m16oiii, veils2
_TITLE_TAIL = re.compile(r"[a-z0-9]{2,}?(halpha|oiii|sii|ha|o3|s2)")
_NOT_A_TAIL = {"alpha", "omaha", "buddha", "pasha", "aloha"}
#: pictures of the stars or a mask made from a line's image: only when there is nothing better
_SIDE_PRODUCTS = {"stars", "staronly", "starsonly", "starmask", "mask"}


def line_in_title(title) -> tuple:
    """(line, score): the one emission line a picture's name says it is, "ha", "oiii" or
    "sii", and how plainly it says so; (None, 0) when it names none, or more than one.

    Stricter than classify_filter_name(), which is made for filter names and finds "ha" in
    Shark: here a line has to be a word of its own (10), the end of a word of three or more
    letters (4: eagleha), or a single letter H, O or S (2)."""
    s = str(title or "").lower().replace("α", "alpha")
    s = re.sub(r"['’]s\b", "", s)                               # Bode's is not sulfur
    s = re.sub(r"\bh[\s_-]*alpha\b", "halpha", s)
    s = re.sub(r"(?<![a-z0-9])([os])[\s_-]+(i{2,3})(?![a-z0-9])", r"\1\2", s)
    words = [w for w in re.split(r"[^a-z0-9]+", s) if w]
    got: dict = {}
    for w in words:
        m = _TITLE_WORD.fullmatch(w)
        if m:
            line, score = _TITLE_WORDS[m.group(1)], 10
        elif w in ("h", "o", "s"):
            line, score = {"h": "ha", "o": "oiii", "s": "sii"}[w], 2
        else:
            m = _TITLE_TAIL.fullmatch(w) if w not in _NOT_A_TAIL else None
            if not m:
                continue
            line, score = _TITLE_WORDS[m.group(1)], 4
        got[line] = max(got.get(line, 0), score)
    if not got:
        return None, 0
    best = max(got.values())
    lines = [line for line, v in got.items() if v == best]
    if len(lines) > 1:                                          # Ha_OIII_blend is neither
        return None, 0
    return lines[0], best


def palette_slot_for(meta, title, colour: bool) -> tuple:
    """(slot, score) of an open image for a tool with a slot per line: "ha", "oiii" or "sii"
    for a mono image, "ha_oiii" or "sii_oiii" for a colour one shot through a dual-band
    filter; (None, 0) for anything else, a finished palette or broadband frame included.

    The filter keyword decides. The name is read when there is no keyword, when the keyword
    says nothing SASpro knows, or when a mono image still carries the dual-band filter it was
    extracted from."""
    name = filter_name_from_metadata(meta)
    kind = classify_filter_name(name) if name else "UNKNOWN"
    if colour:
        if not name:
            kind = classify_filter_name(title)
        slot = {"DUAL_HA_OIII": "ha_oiii", "DUAL_SII_OIII": "sii_oiii"}.get(kind)
        return (slot, 100 if name else 10) if slot else (None, 0)
    line = {"MONO_HA": "ha", "MONO_OIII": "oiii", "MONO_SII": "sii"}.get(kind)
    score = 100
    if line is None and name and kind == "UNKNOWN":
        word = _WORD_ALIAS.get(norm_filter_key(name))           # FILTER = 'H', 'O' or 'S', or R, G, B, L
        if word is not None:
            line = word if word in _TITLE_LINES else None
            if line is None:
                return None, 0
    elif line is None and kind in ("MONO_HB", "DUAL_SII_HB"):
        return None, 0
    if line is None:
        line, score = line_in_title(title)
        if line is None:
            return None, 0
    if set(re.split(r"[^a-z0-9]+", str(title or "").lower())) & _SIDE_PRODUCTS:
        score -= 5
    return line, score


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
