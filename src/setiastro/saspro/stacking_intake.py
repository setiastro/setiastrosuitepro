# src/setiastro/saspro/stacking_intake.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""
What a file added to the Stacking Suite is: a raw light, dark or flat, a master
dark or flat, or something that must not be stacked at all (a finished master
light, a rejection map).

Every way of adding files goes through classify(): the Add Darks / Flats /
Lights / Directory buttons at the bottom of the suite, the Add ... buttons on
each tab and the Pipeline cards. Masters go to the master lists whichever
button brought them in, so pointing Add Directory at a capture folder that
holds MasterDark_300s.fit next to the raw darks just works.

What says a file is a master, strongest first:
  1. IMAGETYP says MASTER ("Master Dark", "Master Flat", "MasterBias", SASpro's
     "MASTER STACK"). PixInsight writes it in FITS and XISF (and XISF's own
     imageType attribute, which the header reader copies into IMAGETYP).
  2. The file name says master or stacked as a word of its own: "MasterDark_",
     "masterFlat_BIN-1_", "master-bias", Siril's "dark_stacked". SASpro's own
     masters say only IMAGETYP = DARK / FLAT, so for them the name is the proof.
  3. NCOMBINE or STACKCNT (Siril) above 1.
  4. A DWARF's own darks (CALI_FRAME), by their names: one finished file per
     exposure, its "bias" a 0 s one (dwarf_names). Its flats stay raw flats:
     they are averages too, but that 0 s dark still has to come off.
Unlike Quick Stack, floating-point pixels are NOT taken as proof: the suite
takes raw frames, and Siril converts raw sequences to 32-bit float.

Dark flats and bias frames count as darks (the suite builds and matches them
as darks; a CMOS bias is a short dark), so their masters go to Master Darks.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

from setiastro.saspro import dwarf_names

LIGHT = "LIGHT"
DARK = "DARK"
FLAT = "FLAT"
MASTER_DARK = "MASTER_DARK"
MASTER_FLAT = "MASTER_FLAT"
MASTER_LIGHT = "MASTER_LIGHT"   # a finished stack: never calibrated as a raw light
NOT_A_FRAME = "NOT_A_FRAME"     # rejection / weight / slope maps
UNKNOWN = ""

RAW_KINDS = (LIGHT, DARK, FLAT)
MASTER_KINDS = (MASTER_DARK, MASTER_FLAT)
LEFT_OUT = (MASTER_LIGHT, NOT_A_FRAME)

# "master" or "stacked" as a word of its own: MasterDark_, master-flat,
# PI_master, dark_stacked. Not "remaster", "mastering" or "unstacked".
_MASTER_NAME_RX = re.compile(
    r"(?:^|[^a-z])(?:master|stacked)(?=$|[^a-z]|dark|flat|bias|offset|light|zero)", re.I)

# IMAGETYP values of files that hold no frame at all.
_NOT_FRAME_WORDS = ("REJMASK", "REJECTION", "WEIGHTMAP", "WEIGHT MAP", "SLOPEMAP",
                    "SLOPE MAP", "DEFECT", "LOCALNORM")


@dataclass(frozen=True)
class Intake:
    kind: str      # one of the constants above
    why: str = ""  # English, for the log: what decided it


def _text(v) -> str:
    try:
        return "" if v is None else str(v).strip()
    except Exception:
        return ""


def _header_get(header, *keys):
    for k in keys:
        try:
            v = header.get(k) if header is not None else None
        except Exception:
            v = None
        if v not in (None, ""):
            return v
    return None


def kind_of_imagetyp(imagetyp: str) -> str:
    """LIGHT, DARK or FLAT from an IMAGETYP value ("" when it says none).
    A flat dark is a DARK; bias / offset / zero frames are DARKs."""
    t = _text(imagetyp).upper()
    if not t:
        return UNKNOWN
    if "FLAT" in t and "DARK" in t:
        return DARK
    if "FLAT" in t:
        return FLAT
    for w in ("DARK", "BIAS", "OFFSET", "ZERO"):
        if w in t:
            return DARK
    for w in ("LIGHT", "OBJECT", "SCIENCE", "STACK"):
        if w in t:
            return LIGHT
    return UNKNOWN


_MASTER_KIND_RX = re.compile(
    r"master[ _-]?(dark[ _-]?flat|flat[ _-]?dark|dark|flat|bias|offset|zero|light)", re.I)


def kind_of_name(path: str) -> str:
    """LIGHT, DARK or FLAT from the file name: the kind after "master" anywhere
    in it ("PacmanMasterLight_", "masterBias_BIN-2"), else Quick Stack's rule
    (the name starts with the kind, "FLAT_Ha_0001", or is "dark_stacked")."""
    stem = os.path.splitext(os.path.basename(str(path)))[0]
    m = _MASTER_KIND_RX.search(stem)
    if m:
        w = re.sub(r"[ _-]", "", m.group(1).lower())
        return {"darkflat": DARK, "flatdark": DARK, "dark": DARK, "bias": DARK,
                "offset": DARK, "zero": DARK, "flat": FLAT, "light": LIGHT}.get(w, UNKNOWN)
    try:
        from setiastro.saspro.quick_stack_worker import _kind_of_name
    except Exception:
        return UNKNOWN
    k = _kind_of_name(stem, folder=False)
    return {"light": LIGHT, "dark": DARK, "bias": DARK, "darkflat": DARK,
            "flat": FLAT}.get(k, UNKNOWN)


# Folder names that say what a frame is: "Darks_2024-10", "DarkFlat_subs" and
# "biasframes" are DARK, "Flats_Lum" and "FlatField" are FLAT, "Lights" and
# "LIGHT_curves" are LIGHT. Prefix match, case ignored; the first pattern that
# matches wins, so "darkflat" and "biasflat" are DARKs, not FLATs. Bias, offset
# and dark-flat folders are DARK for the same reason as in kind_of_imagetyp.
FOLDER_PATTERNS = (
    (re.compile(r"^(darkflat|dark_flat|biasflat|bias_flat)", re.I), DARK),
    (re.compile(r"^(bias|offset)", re.I), DARK),
    (re.compile(r"^dark", re.I), DARK),
    (re.compile(r"^flat", re.I), FLAT),
    (re.compile(r"^light", re.I), LIGHT),
)


def kind_of_folders(path: str, root: str | None = None) -> str:
    """LIGHT, DARK or FLAT from the folders `path` sits in, nearest first
    ("" when none says). With `root`, only the folders below it count: a
    library under D:\\DarkSkies\\ is not a folder of darks. Never touches disk."""
    try:
        folder = os.path.dirname(os.path.abspath(str(path)))
        if root:
            rel = os.path.relpath(folder, os.path.abspath(str(root)))
            if rel == os.curdir or rel.startswith(os.pardir):
                return UNKNOWN
            folder = rel
        parts = [p for p in re.split(r"[\\/]+", folder) if p]
    except (TypeError, ValueError):
        return UNKNOWN
    for name in reversed(parts):
        for rx, kind in FOLDER_PATTERNS:
            if rx.match(name.strip()):
                return kind
    return UNKNOWN


def name_says_master(path: str) -> bool:
    stem = os.path.splitext(os.path.basename(str(path)))[0]
    return bool(_MASTER_NAME_RX.search(stem))


def combined_count(header) -> int:
    """How many frames the file says it combines (NCOMBINE, Siril's STACKCNT)."""
    best = 0
    for k in ("NCOMBINE", "STACKCNT"):
        try:
            best = max(best, int(float(_header_get(header, k) or 0)))
        except (TypeError, ValueError):
            pass
    return best


def _master_of(kind: str) -> str:
    return {DARK: MASTER_DARK, FLAT: MASTER_FLAT, LIGHT: MASTER_LIGHT}.get(kind, UNKNOWN)


def classify(path: str, header, raw_kind: str | None = None) -> Intake:
    """What `path` is. `raw_kind` is the suite's own reading of a raw frame
    (IMAGETYP, then Darks/ Flats/ Lights/ folder names); "" or None when it has
    none. The file name is the last fallback for raw frames."""
    imagetyp = _text(_header_get(header, "IMAGETYP", "FRAMETYP", "FRAME"))
    it_up = imagetyp.upper()
    raw = (raw_kind or "").upper() or UNKNOWN

    if any(w in it_up.replace("_", " ") or w in it_up for w in _NOT_FRAME_WORDS):
        return Intake(NOT_A_FRAME, f"IMAGETYP = {imagetyp}")

    # 1. The header says master.
    if "MASTER" in it_up:
        kind = kind_of_imagetyp(it_up.replace("MASTER", " ")) or kind_of_name(path) or raw
        if kind:
            return Intake(_master_of(kind), f"IMAGETYP = {imagetyp}")

    # 2. The name says master (SASpro's MasterDark_..., PI's masterFlat_...).
    if name_says_master(path):
        # The name's own kind wins over a raw IMAGETYP: a "masterFlat_L" saved
        # with its source lights' header is still the flat it was made as.
        kind = kind_of_name(path) or kind_of_imagetyp(it_up) or raw
        if kind:
            return Intake(_master_of(kind), "file name")

    kind = kind_of_imagetyp(it_up) or raw or kind_of_name(path)

    # 3. The header says how many frames it combines.
    n = combined_count(header)
    if n > 1 and kind:
        return Intake(_master_of(kind), f"combines {n} frames")

    # 4. A DWARF's finished dark.
    said = dwarf_names.read_name(path)
    if said is not None and said.kind == "dark" and said.finished and kind in (DARK, UNKNOWN):
        return Intake(MASTER_DARK, "DWARF file name")

    if kind:
        why = (f"IMAGETYP = {imagetyp}" if kind_of_imagetyp(it_up) else
               "folder name" if raw else "file name")
        return Intake(kind, why)
    return Intake(UNKNOWN, "nothing says")
